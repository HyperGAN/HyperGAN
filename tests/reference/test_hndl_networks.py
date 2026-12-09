"""Trainable config networks preserve gradients, EMA isolation and recovery."""
import copy

import pytest
import torch

from hypergan.config import resolve_config
from hypergan.hndl_networks import build_network
from hypergan.training import ReferenceTrainer


def test_ema_deepcopy_is_independent_and_does_not_consume_rng():
    model = build_network('linear(8)\nbatch_norm()\ntanh()\nlinear()',
                          input_shape=('B', 4), output_shape=('B', 2)).eval()
    model[0].weight.requires_grad_(False)
    state = torch.get_rng_state().clone()
    clone = copy.deepcopy(model)
    assert torch.equal(state, torch.get_rng_state())
    assert not clone.training and not clone[0].weight.requires_grad
    for a, b in zip(model.parameters(), clone.parameters()):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    for a, b in zip(model.buffers(), clone.buffers()):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    x = torch.randn(3, 4)
    torch.testing.assert_close(model(x), clone(x), rtol=0, atol=0)


def test_dtype_moves_and_candidate_double_backward():
    model = build_network('linear(8)\ntanh()\nlinear()',
                          input_shape=('B', 4), output_shape=('B', 1)).double()
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    grad, = torch.autograd.grad(model(x).sum(), x, create_graph=True)
    grad.square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model[0].weight.grad.abs().sum() > 0


def test_default_hndl_trainer_updates_parameters():
    config = resolve_config({})
    trainer = ReferenceTrainer(config)
    before = [p.clone().detach() for p in trainer.graph.parameters()]
    row, _ = trainer.update()
    assert all(torch.isfinite(torch.tensor(row[k])) for k in ('d_loss', 'g_loss'))
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.graph.parameters()))


def test_cast_embedding_keeps_integer_inputs_and_copy_cast_is_independent():
    from hypergan.hndl_networks import HNDLNetwork
    model = HNDLNetwork('embedding(4, 2)\nflatten()', ['B', 1], ['B', 2],
                        input_dtype='int64').double()
    tokens = torch.tensor([[0], [3]])
    clone = copy.deepcopy(model).float()
    assert model(tokens).dtype == torch.float64
    assert clone(tokens).dtype == torch.float32
    torch.testing.assert_close(model(tokens).float(), clone(tokens))


def test_invalid_network_is_rejected_before_tensor_execution():
    with pytest.raises(Exception, match='E_|shape|constraint'):
        build_network('linear(3)', input_shape=('B', 4), output_shape=('B', 2))


def test_named_ports_keep_conditional_connectivity_in_source():
    from hypergan.hndl_networks import HNDLNetwork
    model = HNDLNetwork('joined = concat(z, condition)\nfeatures = linear(joined, 8)\nout = linear(features, 2)',
                        {'z': ['B', 4], 'condition': ['B', 2]},
                        {'out': ['B', 2], 'features': ['B', 8]})
    z = torch.randn(3, 4, requires_grad=True)
    condition = torch.randn(3, 2, requires_grad=True)
    result = model(z=z, condition=condition)
    assert result['out'].shape == (3, 2) and result['features'].shape == (3, 8)
    result['out'].sum().backward()
    assert z.grad.abs().sum() > 0 and condition.grad.abs().sum() > 0


def test_hndl_015_macros_tuple_loops_arithmetic_and_operators():
    """Verify HNDL 0.14–0.15 DSL and operator additions end-to-end through HyperGAN."""
    import math
    from hypergan.hndl_networks import HNDLNetwork
    from hypergan.model_description import module_graph
    from hypergan.ops_info import get_operators

    source = """
    MULT = 2

    def stage_block(c, k=3, reps=1):
        for _ in range(reps):
            b = conv(c, kernel_size=k, padding=k // 2)
            b = conv(b, c * MULT, kernel_size=1)
            b = relu(b)
            b = conv(b, c, kernel_size=1)
        return b

    h = conv(x, 8, kernel_size=3, padding=1, name="stem")
    for c, k in ((8, 3), (16, 3)):
        h = stage_block(c, k=k, reps=1, name="stage")
    h = learned_scale(h, per_channel=True, init_value=0.25, name="ls_4d")
    h = spatial_attention(h, reduction=4, scaled=True, init={"gamma": 0.5}, name="sa_scaled")
    h = diff_augment(h)
    h = global_avg_pool(h)
    h = learned_scale(h, per_channel=True, init_value=0.5, name="ls_2d")
    out = linear(h, 2, name="head")
    """
    net = HNDLNetwork(source, ['B', 3, 8, 8], ['B', 2])
    assert net.network['ls_4d'].gamma.shape == (1, 16, 1, 1)
    assert net.network['ls_2d'].gamma.shape == (1, 16)
    assert net.network['sa_scaled'].scaled is True

    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    y = net(x)
    assert y.shape == (2, 2)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

    # Verify scaled spatial_attention scales QK^T by 1 / sqrt(C // reduction).
    sa_scaled = build_network('spatial_attention(reduction=4, scaled=True, init={"gamma": 1.0})',
                              input_shape=('B', 16, 4, 4), output_shape=('B', 16, 4, 4)).eval()
    sa_unscaled = build_network('spatial_attention(reduction=4, scaled=False, init={"gamma": 1.0})',
                                input_shape=('B', 16, 4, 4), output_shape=('B', 16, 4, 4)).eval()
    sa_unscaled.load_state_dict(sa_scaled.state_dict())
    feat = torch.randn(2, 16, 4, 4)
    mod = sa_scaled[0]
    with torch.no_grad():
        f = mod.f_proj(feat).reshape(2, 4, 16)
        g = mod.g_proj(feat).reshape(2, 4, 16)
        h_v = mod.h_proj(feat).reshape(2, 16, 16)
        attn = (torch.bmm(f.transpose(1, 2), g) / math.sqrt(4)).softmax(dim=-1)
        expected = feat + mod.gamma * torch.bmm(h_v, attn.transpose(1, 2)).reshape(2, 16, 4, 4)
        torch.testing.assert_close(sa_scaled(feat), expected, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(sa_scaled(feat), sa_unscaled(feat))

    # Verify model_description & ops_info surface the new operator args and parameter counts.
    mg = module_graph(net)
    assert mg['status'] == 'built'
    nodes_by_id = {row['id']: row for row in mg['subgraphs'][0]['nodes']}
    assert nodes_by_id['ls_4d']['params'] == 16
    assert nodes_by_id['ls_2d']['params'] == 16
    assert nodes_by_id['sa_scaled']['args']['scaled'] is True

    ops_map = {op['name']: op for op in get_operators()}
    assert 'per_channel' in ops_map['learned_scale']['args']
    assert 'scaled' in ops_map['spatial_attention']['args']


def test_hndl_015_parameter_roles_and_initialize_weights():
    """Verify HNDL 0.15 semantic parameter roles, role-aware init, and BF16 orthogonal QR."""
    import hndl
    from hypergan.hndl_networks import HNDLNetwork

    source = """
    h = conv(x, 16, kernel_size=3, padding=1, name="stem")
    h = group_norm(h, 4, name="gn")
    h = learned_scale(h, per_channel=True, init_value=0.1, name="gate")
    h = spatial_attention(h, reduction=4, scaled=True, init={"gamma": 0.2}, name="attn")
    h = diff_augment(h)
    h = global_avg_pool(h)
    out = linear(h, 2, init={"weight": 0.5}, name="head")
    """
    net = HNDLNetwork(source, ['B', 3, 8, 8], ['B', 2])
    roles = hndl.parameter_roles(net.network)
    assert roles['nodes.n_stem.weight'] == 'projection_weight'
    assert roles['nodes.n_stem.bias'] == 'bias'
    assert roles['nodes.n_gn.weight'] == 'norm_scale'
    assert roles['nodes.n_gn.bias'] == 'norm_bias'
    assert roles['nodes.n_gate.gamma'] == 'residual_gate'
    assert roles['nodes.n_attn.gamma'] == 'residual_gate'
    assert roles['nodes.n_head.weight'] == 'projection_weight'

    gate_before = net.network['gate'].gamma.clone()
    attn_gamma_before = net.network['attn'].gamma.clone()
    gn_weight_before = net.network['gn'].weight.clone()
    head_weight_before = net.network['head'].weight.clone()
    stem_weight_before = net.network['stem'].weight.clone()

    net.network.initialize_weights(weight=hndl.orthogonal(), bias=0.0, seed=11)

    # Residual gates, norm parameters, and explicit node init= overrides stay intact.
    assert torch.equal(net.network['gate'].gamma, gate_before)
    assert torch.equal(net.network['attn'].gamma, attn_gamma_before)
    assert torch.equal(net.network['gn'].weight, gn_weight_before)
    assert torch.equal(net.network['head'].weight, head_weight_before)
    assert not torch.equal(net.network['stem'].weight, stem_weight_before)
    assert torch.count_nonzero(net.network['stem'].bias) == 0

    # Half-precision orthogonal initialization uses float32 QR cleanly on CPU.
    bf16_model = build_network('linear(8, init={"weight": orthogonal()})\nlinear()',
                               input_shape=('B', 4), output_shape=('B', 2)).to(dtype=torch.bfloat16)
    bf16_model.initialize_weights(weight=hndl.orthogonal(), seed=5)
    assert bf16_model[0].weight.dtype == torch.bfloat16
    assert torch.isfinite(bf16_model[0].weight).all()


def test_hndl_016_operators_sandwich_norm_and_weight_matching():
    """Verify HNDL 0.16 operators (zeros_like, stop_grad, masked_attention, ark_attention),
    sandwich_norm transformer blocks, and deterministic structural weight matching."""
    from hndl.torch import load_matched_state_dict
    from hypergan.hndl_networks import HNDLNetwork
    from hypergan.ops_info import get_operators

    ops_map = {op['name']: op for op in get_operators()}
    assert len(ops_map) >= 89
    for op_name in ('zeros_like', 'stop_grad', 'masked_attention', 'ark_attention'):
        assert op_name in ops_map, f'missing HNDL 0.16 operator {op_name}'
    assert 'sandwich_norm' in ops_map['transformer_block']['args']

    # Exercise zeros_like, stop_grad, and transformer_block(..., sandwich_norm=True) in an HNDL graph.
    src_v1 = """
    z0 = zeros_like(x, value=0.0, name="z0")
    h = add(x, z0, name="add_z0")
    h = transformer_block(h, heads=2, mlp_ratio=2, sandwich_norm=True, name="blk0")
    detached = stop_grad(h, name="sg")
    h = add(h, scale(detached, 0.1), name="mix")
    out = pool_tokens(h, mode="mean", name="pool")
    out = linear(out, 2, name="head")
    """
    net_v1 = HNDLNetwork(src_v1, ['B', 4, 8], ['B', 2])
    x = torch.randn(2, 4, 8, requires_grad=True)
    y = net_v1(x)
    assert y.shape == (2, 2)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Structural weight transfer via HNDL 0.16 load_matched_state_dict into a deeper graph.
    src_v2 = """
    z0 = zeros_like(x, value=0.0, name="z0")
    h = add(x, z0, name="add_z0")
    h = transformer_block(h, heads=2, mlp_ratio=2, sandwich_norm=True, name="blk0")
    h = transformer_block(h, heads=2, mlp_ratio=2, sandwich_norm=True, name="blk1")
    detached = stop_grad(h, name="sg")
    h = add(h, scale(detached, 0.1), name="mix")
    out = pool_tokens(h, mode="mean", name="pool")
    out = linear(out, 2, name="head")
    """
    net_v2 = HNDLNetwork(src_v2, ['B', 4, 8], ['B', 2])
    src_sd = {k: v.detach().clone() for k, v in net_v1.network.named_parameters()}
    receipt = load_matched_state_dict(
        net_v2.network,
        src_sd,
        source_plan=net_v1.network.plan,
    )
    assert len(receipt.matched) == len(src_sd)
    assert any('blk1' in k for k in receipt.unmatched_target)
    assert torch.equal(net_v2.network['head'].weight, net_v1.network['head'].weight)
