"""Install ParticleGAN from an explicit source/wheel or PyPI (particlegan>=0.17.0,<0.18).

Uses PARTICLEGAN_SOURCE when configured (reinstalling with --force-reinstall so
an explicit override always wins over pyproject.toml). When PARTICLEGAN_SOURCE is
unset and particlegan is not yet installed, installs particlegan>=0.17.0,<0.18.
"""
import importlib.util
import os
import subprocess
import sys

DEFAULT_REQUIREMENT = 'particlegan>=0.17.0,<0.18'


def main():
    explicit = os.environ.get('PARTICLEGAN_SOURCE', '').strip()
    if explicit:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-deps', '--force-reinstall', explicit],
            check=True,
        )
        return
    if importlib.util.find_spec('particlegan') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', DEFAULT_REQUIREMENT], check=True)


if __name__ == '__main__':
    main()
