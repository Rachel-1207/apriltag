from setuptools import find_packages, setup

package_name = 'tag_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ("share/tag_detector/data", ["data/test_image.png"]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rs',
    maintainer_email='rs@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'twod_detector = tag_detector.twod_detector:main',
            'picture_test = tag_detector.picture_test:main',
            'threed_detector = tag_detector.threed_detector:main',
            'test111 = tag_detector.test111:main',
        ],
    },
)
