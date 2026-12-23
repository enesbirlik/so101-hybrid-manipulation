"""Which detector the helper commands listen to (no ROS)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_manipulation.cube_tracker import cube_topics  # noqa: E402


class Graph:
    def __init__(self, *topics):
        self.topics = topics

    def count_publishers(self, topic):
        return int(topic in self.topics)


WRIST, TOP = "/cubes/detections", "/top_camera/cubes/detections"


def test_wrist_first_top_only_without_it():
    assert cube_topics(Graph(WRIST, TOP), 0.0) == ("/cubes/tracked", WRIST, False)
    assert cube_topics(Graph(TOP), 0.0) == ("/top_camera/cubes/tracked", TOP, True)
    assert cube_topics(Graph(), 0.0, none_s=0.0) == ("/cubes/tracked", WRIST, False)


def test_waits_for_a_slow_discovery():
    class Slow(Graph):
        n = 0

        def count_publishers(self, topic):
            self.n += 1
            return super().count_publishers(topic) if self.n > 6 else 0
    assert cube_topics(Slow(TOP), 0.0, sleep=lambda s: None, none_s=5.0)[2]
