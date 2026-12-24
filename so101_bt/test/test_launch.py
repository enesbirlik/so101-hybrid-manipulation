"""sort_table.launch.py: what it starts, and that nothing but dry:=false leaves the dry mode of the real arm."""

import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

FILE = Path(__file__).resolve().parents[1] / "launch" / "sort_table.launch.py"


def table_sort(monkeypatch, domain, **args):
    """The parameters the launch file gives to table_sort."""
    monkeypatch.setenv("ROS_DOMAIN_ID", domain)
    spec = importlib.util.spec_from_file_location("sort_table_launch", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context, found = LaunchContext(), {}
    context.launch_configurations.update(args)
    for e in module.generate_launch_description().entities:
        if isinstance(e, (DeclareLaunchArgument, OpaqueFunction)):
            e.execute(context)
        elif isinstance(e, Node) and e.condition is None:
            for p in e._Node__parameters:
                if isinstance(p, dict):
                    found.update({k[0].text: v.evaluate(context) for k, v in p.items()})
    return found


@pytest.mark.parametrize("args, dry, expect_mock", [
    ({"mock": "false"}, True, False), ({"mock": "false", "dry": "false"}, False, False), ({}, False, True),
    ({"control": "false", "run": "true"}, False, True),            # mock:=false forgotten: the node refuses the real arm
])
def test_dry_and_which_arm(monkeypatch, args, dry, expect_mock):
    p = table_sort(monkeypatch, "53", **args)
    assert p["dry"] is dry and p["expect_mock"] is expect_mock


def test_no_mock_on_the_real_arms_domain(monkeypatch):
    for domain in ("0", ""):
        with pytest.raises(RuntimeError, match="domain 0"):
            table_sort(monkeypatch, domain)
    assert table_sort(monkeypatch, "0", mock="false")["dry"] is True
