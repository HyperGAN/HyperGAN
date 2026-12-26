"""Versioned JSON schemas for the public observation API (OpenAPI 3.1)."""

HASH = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
CURSOR = {'type': 'string', 'maxLength': 4096}
SAFE_INTEGER = {'type': 'integer', 'minimum': 0, 'maximum': 9007199254740991}


def ref(name):
    return {'$ref': '#/components/schemas/' + name}


def object_schema(properties, required=(), **extra):
    return {'type': 'object', 'properties': properties, 'required': list(required), **extra}


def schemas():
    source = object_schema({'run_id': {'type': 'string'}, 'stream_id': {'type': 'string'},
        'stream_generation': {'type': 'string'}, 'attempt_id': {'type': 'string'},
        'sequence': {'type': 'integer', 'minimum': 1}},
        ('run_id', 'stream_id', 'stream_generation', 'attempt_id', 'sequence'))
    emission = object_schema({'id': HASH, 'definition_hash': HASH, 'value': {'type': 'number'},
        'key': {'type': 'array', 'prefixItems': [{'type': 'string'}, {'type': 'string'}, SAFE_INTEGER],
                'minItems': 3, 'maxItems': 3}}, ('id', 'definition_hash', 'value', 'key'), additionalProperties=False)
    frame = object_schema({'schema_version': {'const': 1}, 'map_revision': HASH,
        'projection_sequence': {'type': 'integer', 'minimum': 1}, 'source_cursor': CURSOR,
        'source': ref('SourceIdentity'), 'emissions': {'type': 'array', 'maxItems': 128, 'items': ref('Emission')}},
        ('schema_version', 'map_revision', 'projection_sequence', 'source_cursor', 'source', 'emissions'))
    histogram = object_schema({'edges': {'type': 'array', 'minItems': 2, 'maxItems': 513, 'items': {'type': 'number'}},
        'counts': {'type': 'array', 'minItems': 1, 'maxItems': 512, 'items': {'type': 'number', 'minimum': 0}}},
        ('edges', 'counts'), additionalProperties=False)
    event = object_schema({**source['properties'], 'schema_version': {'const': 2}, 'event': {'type': 'string'},
        'step': SAFE_INTEGER, 'catalog': HASH, 'metrics': {'type': 'object', 'additionalProperties': {'type': 'number'}},
        'measurement_status': {'type': 'object'},
        'samples_seen': {**SAFE_INTEGER, 'description': 'Completed updates times the global batch size.'},
        'training_seconds': {'type': 'number', 'minimum': 0,
                             'description': 'Cumulative training wall clock across attempts at this update.'},
        'steps_per_second': {'type': 'number', 'minimum': 0,
                             'description': 'Trailing-window throughput; absent until a positive duration is measured.'},
        'distributions':{'type': 'object', 'additionalProperties': ref('Histogram')},
        'evaluation_id': {'type': 'string', 'pattern': r'^(?:step-\d+-[A-Za-z0-9_.-]+|[0-9a-f]{32})$'},
        'status': {'enum': ['complete', 'failed', 'cancelled']},
        'source_position_known': {'type': 'boolean', 'description': 'False on failures before snapshot load; step is not a measurement position.'},
        'snapshot_sha256': HASH, 'snapshot_identity': {'type': 'object'}, 'protocol_sha256': HASH,
        'evaluation_protocol': {'type': 'object', 'description': 'Immutable numerical, data, factory, RNG, sample count and runtime protocol.'}}, (*source['required'], 'schema_version', 'event', 'step', 'catalog'))
    point = object_schema({'value': {'type': 'number'}, 'position': {'type': 'array',
        'prefixItems': [SAFE_INTEGER, {'type': 'string', 'maxLength': 128}], 'minItems': 2, 'maxItems': 2}},
        ('value', 'position'))
    envelope = object_schema({'reducer': {'const': 'envelope/v1'}, 'version': {'const': 1}, 'count': SAFE_INTEGER,
        **{key: {'oneOf': [ref('Point'), {'type': 'null'}]} for key in ('first', 'min', 'max', 'last')}},
        ('reducer', 'version', 'count', 'first', 'min', 'max', 'last'), additionalProperties=False)
    group = object_schema({'key': {'type': 'array', 'prefixItems': [{'type': 'string'}, HASH,
        {'type': 'string'}, SAFE_INTEGER], 'minItems': 4, 'maxItems': 4}, 'state': ref('EnvelopeState')}, ('key', 'state'))
    lineage = {'type': 'array', 'maxItems': 4096, 'items': object_schema({
        'attempt_id': {'type': 'string'}, 'through_step': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]}},
        ('attempt_id', 'through_step'))}
    bootstrap = object_schema({'schema_version': {'const': 1}, 'run_id': {'type': 'string'},
        'map_revision': HASH, 'view_revision': HASH, 'module_sha256': HASH, 'bucket_steps': SAFE_INTEGER,
        'lineage_revision': HASH, 'lineage': lineage, 'groups': {'type': 'array', 'maxItems': 2048, 'items': ref('Group')},
        'cursor': CURSOR, 'projection_sequence': SAFE_INTEGER, 'coverage': object_schema({'complete': {'const': True}}, ('complete',)),
        'step_from': SAFE_INTEGER, 'step_to': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]}},
        ('schema_version', 'run_id', 'map_revision', 'view_revision', 'module_sha256', 'bucket_steps',
         'lineage_revision', 'lineage', 'groups', 'cursor', 'projection_sequence', 'coverage'))
    page = object_schema({'cursor': CURSOR, 'has_more': {'type': 'boolean'}, 'partial_tail': {'type': 'boolean'},
        'events': {'type': 'array', 'maxItems': 1000, 'items': ref('Event')},
        'event_cursors': {'type': 'array', 'items': CURSOR},
        'frames': {'type': 'array', 'maxItems': 1000, 'items': ref('ProjectionFrame')},
        'frame_cursors': {'type': 'array', 'items': CURSOR}}, ('cursor', 'has_more', 'partial_tail'))
    ideal = object_schema({
        'kind': {'enum': ['higher', 'lower', 'target']},
        'label': {'type': 'string'},
        'tooltip': {'type': 'string'},
        'target': {'type': 'number'},
        'display': {'type': 'string'},
        'note': {'type': 'string'},
    }, ('kind', 'label', 'tooltip'))
    catalog = object_schema({'schema_version': {'const': 1}, 'metrics': {'type': 'object',
        'additionalProperties': object_schema({'definition_hash': HASH, 'kind': {'enum': ['scalar', 'histogram']},
            'source': {'type': 'string'}, 'label': {'type': 'string'}, 'unit': {'type': 'string'},
            'direction': {'enum': ['none', 'minimize', 'maximize']}, 'ideal': ref('MetricIdeal'),
            'scope': {'type': 'string'}, 'specification': {'type': 'object'}},
            ('definition_hash', 'kind', 'source'))}}, ('schema_version', 'metrics'))
    stream_frame = object_schema({'stream_id': {'type': 'string'}, 'cursor': CURSOR,
        'frame': {'oneOf': [ref('Event'), ref('ProjectionFrame')]}}, ('stream_id', 'cursor', 'frame'))
    batch_frame = object_schema({
        'projection_sequence': {'type': 'integer', 'minimum': 1},
        'source': ref('SourceIdentity'),
        'emissions': {'type': 'array', 'maxItems': 128, 'items': ref('Emission')},
    }, ('projection_sequence', 'source', 'emissions'))
    stream_frame_batch = object_schema({
        'stream_id': {'type': 'string'},
        'map_revision': HASH,
        'run_id': {'type': 'string'},
        'start_sequence': {'type': 'integer', 'minimum': 1},
        'end_sequence': {'type': 'integer', 'minimum': 1},
        'cursor': CURSOR,
        'frames_count': {'type': 'integer', 'minimum': 1},
        'latest_step': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'frames': {'type': 'array', 'items': batch_frame},
        'cadence': {'type': 'object'},
    }, ('stream_id', 'map_revision', 'run_id', 'start_sequence', 'end_sequence', 'cursor', 'frames_count', 'frames'))
    federated_summary = object_schema({
        'role': {'type': 'string'},
        'phase': {'type': 'string'},
        'merge_rule': {'type': ['string', 'null']},
        'stop_on': {'type': ['string', 'null']},
        'master_version': SAFE_INTEGER,
        'master_step': SAFE_INTEGER,
        'merged_worker_steps': SAFE_INTEGER,
        'effective_steps': SAFE_INTEGER,
        'syncs': SAFE_INTEGER,
        'rejected': SAFE_INTEGER,
        'active_workers': SAFE_INTEGER,
        'stale_workers': SAFE_INTEGER,
        'dropped_workers': SAFE_INTEGER,
        'quarantined_workers': SAFE_INTEGER,
        'total_workers': SAFE_INTEGER,
        'master_gpu_count': SAFE_INTEGER,
        'active_swarm_gpus': SAFE_INTEGER,
        'active_islands': SAFE_INTEGER,
        'gpu_inventory': {'type': 'object', 'additionalProperties': SAFE_INTEGER},
        'master_steps_per_second': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'effective_steps_per_second': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'speedup_ratio': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'last_staleness': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'last_delta_norm': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'last_step_delta_norm': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'mean_worker_rtt_ms': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'mean_worker_gpu_util_pct': {'oneOf': [{'type': 'number', 'minimum': 0, 'maximum': 100}, {'type': 'null'}]},
        'mean_sync_stall_ms': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'bytes_in': SAFE_INTEGER,
        'bytes_out': SAFE_INTEGER,
        'delta_replies_sent': SAFE_INTEGER,
        'full_replies_sent': SAFE_INTEGER,
        'bytes_saved_delta': SAFE_INTEGER,
        'bytes_saved_compression': SAFE_INTEGER,
        'trainable_bytes': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'excluded_frozen_bytes': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'coordinator_epoch': {'type': ['string', 'integer', 'null']},
        'uri': {'type': ['string', 'null']},
        'quic_uri': {'type': ['string', 'null']},
        'transport': {'type': ['string', 'null']},
        'wire_compression': {'type': ['string', 'null']},
        'tls_pin': {'type': ['string', 'null']},
        'config': {'type': ['object', 'null']},
    })
    federated_worker = object_schema({
        'worker_id': {'type': ['string', 'integer']},
        'session_id': {'type': ['string', 'null']},
        'label': {'type': ['string', 'null']},
        'hostname': {'type': ['string', 'null']},
        'remote_addr': {'type': ['string', 'null']},
        'gpu_name': {'type': ['string', 'null']},
        'gpu_count': SAFE_INTEGER,
        'batch_size': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'precision': {'type': ['string', 'null']},
        'transport_proto': {'type': ['string', 'null']},
        'state': {'type': 'string'},
        'local_steps_per_second': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'round_progress_steps': SAFE_INTEGER,
        'round_target_steps': SAFE_INTEGER,
        'last_seen_at': {'oneOf': [{'type': 'number'}, {'type': 'null'}]},
        'lease_seconds': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'heartbeat_age_s': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'lease_remaining_s': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'rtt_ms_ema': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'gpu_util_pct': {'oneOf': [{'type': 'number', 'minimum': 0, 'maximum': 100}, {'type': 'null'}]},
        'sync_stall_ms_ema': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'async_overlap_enabled': {'type': 'boolean'},
        'last_staleness': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'mean_staleness': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'last_delta_norm': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'last_local_steps': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'last_step_delta_norm': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
        'syncs_accepted': SAFE_INTEGER,
        'syncs_rejected': SAFE_INTEGER,
        'consecutive_rejections': SAFE_INTEGER,
        'total_local_steps': SAFE_INTEGER,
        'bytes_in': SAFE_INTEGER,
        'bytes_out': SAFE_INTEGER,
        'joined_at': {'oneOf': [{'type': 'number'}, {'type': 'null'}]},
        'disconnected_at': {'oneOf': [{'type': 'number'}, {'type': 'null'}]},
        'disconnect_reason': {'type': ['string', 'null']},
    })
    federated_snapshot = object_schema({
        'schema_version': {'type': 'integer', 'minimum': 1},
        'role': {'type': 'string'},
        'phase': {'type': 'string'},
        'uri': {'type': ['string', 'null']},
        'quic_uri': {'type': ['string', 'null']},
        'transport': {'type': ['string', 'null']},
        'wire_compression': {'type': ['string', 'null']},
        'coordinator_epoch': {'type': ['string', 'integer', 'null']},
        'merge_rule': {'type': ['string', 'null']},
        'stop_on': {'type': ['string', 'null']},
        'updated_at': {'type': ['string', 'number', 'null']},
        'trainable_bytes': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'excluded_frozen_bytes': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
        'summary': ref('FederatedSummary'),
        'master': {'type': 'object'},
        'workers': {'type': 'array', 'items': ref('FederatedWorker')},
        'guard': {'type': 'object'},
        'recent_events': {'type': 'array', 'items': {'type': 'object'}},
    }, ('schema_version', 'role', 'phase', 'summary', 'workers'))
    control = object_schema({'stream_id': {'type': 'string'}, 'run': ref('Run'), 'federated': ref('FederatedSnapshot'),
                            'reason': {'type': 'string'}, 'status': {'type': 'string'}, 'job_id': HASH})
    run = object_schema({'run_id': {'type': 'string'}, 'attempt_id': {'type': 'string'}, 'name': {'type': 'string'},
        'status': {'type': 'string'}, 'steps': SAFE_INTEGER, 'total_steps': SAFE_INTEGER,
        'last_durable_step': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]}, 'metrics_catalog': HASH,
        'training_seconds': {'type': 'number', 'minimum': 0,
                             'description': 'Cumulative wall clock inside training attempts; idle time between attempts is excluded.'},
        'steps_per_second': {'type': 'number', 'minimum': 0,
                             'description': 'Trailing average over the last completed updates of the current attempt.'},
        'samples_seen': {**SAFE_INTEGER, 'description': 'Completed updates times the global batch size.'},
        'estimated_training_flops': {'type': 'integer', 'minimum': 0,
            'description': 'Estimated floating-point operations across completed updates on all ranks and attempts. '
                           'Uses PyTorch operator formulas on sampled training updates.'},
        'global_batch_size': SAFE_INTEGER,
        'evaluation_schedule': {'type': 'object', 'additionalProperties': object_schema({
            'status': {'enum': ['running', 'complete', 'failed', 'skipped', 'cancelled', 'pending', 'disabled']},
            'source_step': SAFE_INTEGER, 'next_step': {'oneOf': [SAFE_INTEGER, {'type': 'null'}]},
            'skipped_busy': SAFE_INTEGER, 'last_skipped_step': SAFE_INTEGER,
            'reason': {'type': 'string'}, 'evaluation_id': {'type': 'string'},
            'execution_mode': {'enum': ['pause', 'parallel', 'external']},
            'configured_execution_mode': {'enum': ['auto', 'pause', 'parallel']},
            'training_paused': {'type': 'boolean'}, 'shared_gpu': {'type': 'boolean'},
            'device': {'type': 'string'}, 'hostname': {'type': 'string'},
            'phase': {'type': 'string'}, 'samples_done': SAFE_INTEGER, 'sample_count': SAFE_INTEGER,
            'progress': {'type': 'number', 'minimum': 0, 'maximum': 1},
            'samples_per_second': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'elapsed_seconds': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'eta_seconds': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'started_at': {'type': 'string'}, 'seconds': {'type': 'number', 'minimum': 0},
            'queued': {'type': 'boolean'}, 'queued_step': SAFE_INTEGER}, ('status',))},
        'active_evaluations': {'type': 'array', 'items': object_schema({
            'evaluation_id': {'type': 'string'}, 'metric_id': {'type': 'string'},
            'status': {'enum': ['running']}, 'source_step': SAFE_INTEGER,
            'execution_mode': {'enum': ['pause', 'parallel', 'external']},
            'configured_execution_mode': {'enum': ['auto', 'pause', 'parallel']},
            'training_paused': {'type': 'boolean'}, 'shared_gpu': {'type': 'boolean'},
            'device': {'type': 'string'}, 'hostname': {'type': 'string'},
            'phase': {'type': 'string'}, 'samples_done': SAFE_INTEGER, 'sample_count': SAFE_INTEGER,
            'progress': {'type': 'number', 'minimum': 0, 'maximum': 1},
            'samples_per_second': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'elapsed_seconds': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'eta_seconds': {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]},
            'started_at': {'type': 'string'}}, ('evaluation_id', 'metric_id', 'status'))},
        'training_paused_for_evaluation': {'type': 'boolean'},
        'durable_event_boundary': object_schema({'schema_version': {'const': 1},
            'run_id': {'type': 'string'}, 'attempt_id': {'type': 'string'}, 'step': SAFE_INTEGER,
            'sequence': SAFE_INTEGER, 'offset': SAFE_INTEGER, 'sha256': HASH}),
        'metric_consistency': object_schema({'status': {'enum': ['pending', 'caught_up', 'unavailable']},
            **{key: {'oneOf': [SAFE_INTEGER, {'type': 'null'}]}
               for key in ('committed_step', 'committed_offset', 'projected_offset')}},
            ('status', 'committed_step', 'committed_offset', 'projected_offset')),
        'metric_ideals': {'type': 'object', 'additionalProperties': ref('MetricIdeal')},
        'federated': ref('FederatedSummary')}, ('status',))
    graph = object_schema({'status': {'enum': ['built', 'built-no-hndl', 'captured', 'unavailable']},
        'reason': {'type': 'string'}, 'origin': {'type': 'string'}, 'parameters': {'type': 'object'},
        'subgraphs': {'type': 'array', 'maxItems': 64, 'items': object_schema({
            'module_path': {'type': 'string'}, 'node_count': SAFE_INTEGER, 'nodes_truncated': {'type': 'boolean'},
            'semantic_digest': {'type': 'string'}, 'nodes': {'type': 'array', 'maxItems': 512, 'items': {'type': 'object'}}},
            ('nodes',))}}, ('status',))
    network = object_schema({'name': {'type': 'string'},
        'role': {'enum': ['generator', 'critic', 'encoder', 'auxiliary', 'alias']},
        'optimizer_group': {'type': 'string'}, 'factory': {'type': 'string'}, 'inputs': {'type': 'object'},
        'trainable': {'type': 'boolean'}, 'reuse_of': {'type': 'string'},
        'input_shape': {}, 'output_shape': {}, 'source': {'type': 'object'},
        'templates': {'type': 'array', 'items': {'type': 'object'}}, 'graph': ref('NetworkGraph')},
        ('name', 'role', 'factory', 'graph'))
    loss_term = object_schema({'id': {'type': 'string'}, 'kind': {'type': ['string', 'null']},
        'metric': {'type': ['string', 'null']}, 'metric_note': {'type': ['string', 'null']}}, ('id', 'metric'))
    model = object_schema({'schema_version': {'const': 1}, 'run_id': {'type': 'string'}, 'name': {'type': ['string', 'null']},
        'config_sha256': {'oneOf': [HASH, {'type': 'null'}]}, 'provenance': {'type': 'object'},
        'formulation': object_schema({'family': {'enum': ['particlegan']}, 'name': {'type': 'string'},
            'loss': {'type': 'string'}, 'equations': {'type': 'object'}, 'parameters': {'type': 'object'},
            'raw': {'type': 'object'}}, ('family', 'name', 'parameters')),
        'prior': {'type': 'object'},
        'losses': object_schema({'discriminator': {'type': 'array', 'items': ref('LossTerm')},
            'generator': {'type': 'array', 'items': ref('LossTerm')}, 'totals': {'type': 'object'}},
            ('discriminator', 'generator', 'totals')),
        'optimizers': {'type': 'object'}, 'networks': {'type': 'array', 'items': ref('Network')},
        'edges': {'type': 'array', 'items': object_schema({'from': {'type': 'string'}, 'to': {'type': 'string'},
            'port': {'type': 'string'}, 'path': {'type': 'string'}, 'detached': {'type': 'boolean'}}, ('from', 'to'))},
        'data': {'type': 'object'}, 'training': {'type': 'object'}, 'sampling': {'type': 'object'},
        'warnings': {'type': 'array', 'items': {'type': 'string'}}},
        ('schema_version', 'formulation', 'losses', 'optimizers', 'networks'),
        description='Local absolute paths are shown as …/basename.')
    artifact_file = object_schema({
        'path': {'type': 'string'},
        'name': {'type': 'string'},
        'size_bytes': SAFE_INTEGER,
        'mtime': {'type': 'number'},
        'mtime_iso': {'type': 'string'},
        'extension': {'type': 'string'},
        'kind': {'enum': ['json', 'markdown', 'other']},
        'media_type': {'type': 'string'},
        'previewable': {'type': 'boolean'},
        'preview_url': {'type': ['string', 'null']},
        'download_url': {'type': 'string'},
    }, ('path', 'name', 'size_bytes', 'mtime', 'mtime_iso', 'extension', 'kind',
        'media_type', 'previewable', 'preview_url', 'download_url'))
    artifact_files = object_schema({
        'schema_version': {'const': 1},
        'run_id': {'type': 'string'},
        'max_preview_bytes': SAFE_INTEGER,
        'truncated_list': {'type': 'boolean'},
        'files': {'type': 'array', 'items': ref('ArtifactFile')},
    }, ('schema_version', 'run_id', 'max_preview_bytes', 'truncated_list', 'files'))
    artifact_preview = object_schema({
        'schema_version': {'const': 1},
        'run_id': {'type': 'string'},
        'path': {'type': 'string'},
        'name': {'type': 'string'},
        'extension': {'enum': ['.json', '.md']},
        'kind': {'enum': ['json', 'markdown']},
        'media_type': {'type': 'string'},
        'content': {'type': 'string'},
        'size_bytes': SAFE_INTEGER,
        'preview_bytes': SAFE_INTEGER,
        'max_preview_bytes': SAFE_INTEGER,
        'truncated': {'type': 'boolean'},
        'mtime': {'type': 'number'},
        'mtime_iso': {'type': 'string'},
        'download_url': {'type': 'string'},
    }, ('schema_version', 'run_id', 'path', 'name', 'extension', 'kind', 'media_type',
        'content', 'size_bytes', 'preview_bytes', 'max_preview_bytes', 'truncated',
        'mtime', 'mtime_iso', 'download_url'))
    return {'Histogram': histogram, 'SourceIdentity': source, 'Emission': emission, 'ProjectionFrame': frame, 'Event': event,
            'Point': point, 'EnvelopeState': envelope, 'Group': group, 'Bootstrap': bootstrap,
            'Page': page, 'MetricIdeal': ideal, 'Catalog': catalog, 'StreamFrame': stream_frame, 'StreamFrameBatch': stream_frame_batch, 'StreamControl': control,
            'Run': run, 'Model': model, 'Network': network, 'NetworkGraph': graph, 'LossTerm': loss_term,
            'FederatedSummary': federated_summary, 'FederatedWorker': federated_worker, 'FederatedSnapshot': federated_snapshot,
            'ArtifactFile': artifact_file, 'ArtifactFiles': artifact_files, 'ArtifactPreview': artifact_preview,
            'Error': object_schema({'error': {'type': 'string'}}, ('error',)),
            'Pending': object_schema({'status': {'enum': ['indexing', 'reducing']},
                                     'reason': {'type': 'string'}, 'job_id': HASH}, ('status',))}


def enrich(document):
    document['components']['schemas'] = schemas()
    for path, operations in document['paths'].items():
        operation = operations.get('get')
        if not operation:
            continue
        selected = (
            'Bootstrap' if path.endswith('/bootstrap')
            else 'Catalog' if path.endswith('/catalog')
            else 'Page' if path.endswith('/events')
            else 'Model' if path.endswith('/model')
            else 'FederatedSnapshot' if path.endswith('/federated')
            else 'ArtifactFiles' if path.endswith('/artifacts/files')
            else 'ArtifactPreview' if path.endswith('/artifacts/preview')
            else 'Run' if path.endswith('/{run_id}')
            else None
        )
        if selected:
            operation['responses']['200']['content'] = {'application/json': {'schema': ref(selected)}}
        elif path.endswith('/artifacts/download'):
            operation['responses']['200']['content'] = {'application/octet-stream': {'schema': {'type': 'string', 'format': 'binary'}}}
        operation['responses']['202']['content'] = {'application/json': {'schema': ref('Pending')}}
        for status in ('400', '401', '404'):
            operation['responses'][status]['content'] = {'application/json': {'schema': ref('Error')}}
        if path.endswith('/artifacts/preview') or path.endswith('/artifacts/download'):
            operation['responses']['403'] = {'description': 'Hidden, secret, or symlink artifact forbidden',
                                             'content': {'application/json': {'schema': ref('Error')}}}
        if path.endswith('/artifacts/preview'):
            operation['responses']['415'] = {'description': 'Artifact extension does not support text preview',
                                             'content': {'application/json': {'schema': ref('Error')}}}
        query = {}
        required_query = set()
        if path.endswith('/bootstrap'):
            query = {'series': {'type': 'string', 'description': 'Comma-separated 1..32 metric IDs'},
                     'bucket_steps': {'type': 'integer', 'minimum': 1}, 'step_from': SAFE_INTEGER, 'step_to': SAFE_INTEGER}
            required_query.add('series')
        elif path.endswith('/events'):
            query = {'cursor': CURSOR, 'stream_id': {'type': 'string'}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 1000}}
        elif path.endswith('/catalog'):
            query = {'revision': HASH}
        elif path.endswith('/artifacts/preview'):
            query = {
                'path': {'type': 'string', 'maxLength': 512, 'description': 'Relative POSIX path inside runs/<slug>/artifacts/'},
                'max_bytes': {'type': 'integer', 'minimum': 1, 'maximum': 524288, 'description': 'Optional UTF-8 preview byte cap (default 262144)'},
            }
            required_query.add('path')
        elif path.endswith('/artifacts/download'):
            query = {
                'path': {'type': 'string', 'maxLength': 512, 'description': 'Relative POSIX path inside runs/<slug>/artifacts/'},
            }
            required_query.add('path')
        elif path.endswith('/stream'):
            query = {
                'stream_id': {'type': 'string', 'description': 'training, projection:<map revision>, evaluation:<id>, or *'},
                'cursor': CURSOR,
                'frames': {'type': 'string', 'enum': ['0', '1'], 'description': 'Set 0 for control-only notifications without frame delivery'},
                'framing': {'type': 'string', 'enum': ['raw', 'adaptive'], 'description': 'Adaptive frame-rate batching for projection streams'},
                'series': {'type': 'string', 'description': 'Optional comma-separated metric IDs to include in adaptive frame batches'},
                'target_fps': {'type': 'number', 'minimum': 1.0, 'maximum': 10.0, 'description': 'Optional target adaptive stream frame rate (Hz)'},
            }
            operation['responses']['200']['content'] = {'text/event-stream': {'schema': {'type': 'string'}}}
            operation['x-sse-events'] = {'frame': ref('StreamFrame'), 'frame_batch': ref('StreamFrameBatch'), **{name: ref('StreamControl') for name in
                ('ready', 'heartbeat', 'stream_added', 'metadata', 'artifacts', 'federated', 'bootstrap_ready', 'gap', 'reset_required', 'discovery_error')}}
        operation['parameters'].extend({'name': name, 'in': 'query', 'schema': schema,
                                         'required': name in required_query}
                                        for name, schema in query.items())
    return document
