from setuptools import find_packages, setup

package_name = "so101_policy"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/scripts", ["scripts/to_lerobot.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Enes Birlik",
    maintainer_email="76901870+enesbirlik@users.noreply.github.com",
    description="Automatic SO-101 pick-and-place demonstrations recorded from ROS and converted to a LeRobot dataset.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "so101_record_demos = so101_policy.record_demos:main",
        ],
    },
)
