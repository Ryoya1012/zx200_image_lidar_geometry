from setuptools import find_packages, setup

package_name = 'zx200_image_lidar_geometry'

setup(
    name=package_name,
    version='0.1.0',

    packages=find_packages(
        exclude=['test']
    ),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            [
                'resource/' + package_name
            ]
        ),
        (
            'share/' + package_name,
            [
                'package.xml'
            ]
        ),
    ],

    install_requires=[
        'setuptools',
    ],

    zip_safe=True,

    maintainer='Ryoya Sato',

    description=(
        'Camera-LiDAR geometry processing package for ZX200. '
        'Estimates global 3D coordinates and real-world dimensions '
        'from image pixels using camera images, LiDAR point clouds, '
        'vehicle pose, and TF.'
    ),

    license='Apache-2.0',

    tests_require=[
        'pytest'
    ],

    entry_points={
        'console_scripts': [
            'measure = zx200_image_lidar_geometry.measurement_ui:main',
            'summarize_accuracy = zx200_image_lidar_geometry.validation:main',
        ],
    },

    scripts=[
        'scripts/zx200_image_lidar_geometry_v1.py',
        'scripts/summarize_tp_accuracy.py',
    ],
)
