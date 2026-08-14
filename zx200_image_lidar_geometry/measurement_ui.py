#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys

from ament_index_python.packages import get_package_prefix


PACKAGE_NAME = 'zx200_image_lidar_geometry'


def main():

    prefix = Path(
        get_package_prefix(PACKAGE_NAME)
    )

    script = (
        prefix
        / 'lib'
        / PACKAGE_NAME
        / 'zx200_image_lidar_geometry_v1.py'
    )

    if not script.exists():

        print(
            f'ERROR: measurement script not found:\n'
            f'  {script}',
            file=sys.stderr
        )

        return 1

    command = [
        sys.executable,
        str(script),
        *sys.argv[1:],
    ]

    return subprocess.call(
        command
    )


if __name__ == '__main__':
    raise SystemExit(main())
