// Cube pick and place from the GUI: the buttons shared by the 3D view's popup and the TASKS panel,
// and the checks behind them. The selection itself is made by clicking in the 3D view (robot_view).
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

#include <raylib.h>

#include "ros_link.hpp"

namespace so101_dashboard
{

class TaskRunner;

// Where picking and placing work, measured like the pick node does: the distance of the cube centre
// from the base_link z axis. From the pick node's reach table (/cube_pick_place/reach) when it
// publishes one; else this fixed ring (vertical jaws, older pick nodes).
constexpr float REACH_MIN_M = 0.15f;
constexpr float REACH_MAX_M = 0.29f;

// A cube seen by the detector within this long is drawn as live, in the 3D view and on the camera image [s].
constexpr double CUBE_LIVE_S = 1.5;

// Which band of the reach table: where some / every cube yaw can be picked, or where a held cube
// can be put down (vertical jaws; a table without place columns gives the some-yaw pick band).
enum class Reach {SomeYaw, EveryYaw, Place};

// The reach band at `pan_deg` (atan2(y, x) in base_link), interpolated between the table's pans.
// False where nothing reaches (outside the table's pans, or NaN). Without a table: the fixed ring
// at every pan.
bool reach_band(const ReachTable & table, float pan_deg, Reach kind, float & near, float & far);
bool has_place_band(const ReachTable & table);

// Everything the buttons depend on, read once per frame.
struct CubeUi
{
  bool running = false;          // any task
  bool limp = false;             // torque off
  bool pick_online = false;      // /pick_cube
  bool place_online = false;     // /place_cube
  bool look_online = false;      // /cube_pick_place/overview
  bool node_state = false;       // the pick node publishes its own state topic
  bool node_busy = false;
  Holding holding;
  int held = -1;                 // held cube index, -1: none or unknown
  CubeSelection sel;
  ReachTable reach;              // the pick node's reach table, empty: the fixed ring
  bool selected_seen = false;    // the selected cube is in /cubes/markers or /cubes/tracked
  float selected_x = 0.0f, selected_y = 0.0f;
};

CubeUi cube_ui(State & state, TaskRunner & tasks);
bool holding(const CubeUi & ui);
std::string held_name(const CubeUi & ui);   // "K2", or "the cube" when the node did not say which
// Empty when (x, y) is within reach (the table's some-yaw pick band, the place band for a place,
// or the fixed ring); else why not.
std::string reach_problem(const ReachTable & table, float x, float y, bool place = false);

// What a click hit: a cube (index, -1: none) and its centre, or a table point (base_link).
struct SceneHit
{
  int cube = -1;
  float cube_x = 0.0f, cube_y = 0.0f;
  bool table = false;
  float x = 0.0f, y = 0.0f;
};
// A cube as a click target.
struct PickBox
{
  int index = -1;
  std::array<float, 3> position{};
  float yaw = 0.0f, edge = 0.03f;
};
// What a ray (base_link) meets first: the nearest cube box, else the table plane at table_z.
SceneHit pick_scene(const Ray & ray, const std::vector<PickBox> & boxes, float table_z);
// Applies a click of the 3D view or the top camera image to the selection: selects a cube, or, while
// a cube is held, sets the place or stack target. Returns what it did (for the log).
std::string select_at(State & state, const SceneHit & hit);

// Drag and drop: press on a cube, drag it to a table point or onto another cube, let go: the arm picks it and
// puts it there (queue_move). One per view, updated each frame right after the view's InvisibleButton.
// `under(skip)`: what the mouse is over, without cube `skip`. True while the mouse button belongs to a cube.
class CubeDragger
{
public:
  bool update(State & state, const std::function<SceneHit(int skip)> & under);

private:
  enum class Phase {None, Pressed, Dragging, Ended};   // Ended: refused or cancelled, until the button is up
  Phase phase_ = Phase::None;
  int cube_ = -1;
};
// Its steps, also for the test hook. begin: false when the cube cannot be moved now (the views say why).
bool drag_begin(State & state, int cube);
void drag_over(State & state, const SceneHit & hit);
std::string drag_drop(State & state);   // what it did (for the log)

// The actions behind the buttons (and the test hook). Each returns false when it did not start.
bool pick_selected(State & state, TaskRunner & tasks);
bool place_at_target(State & state, TaskRunner & tasks);
bool stack_on_target(State & state, TaskRunner & tasks);
// Helper commands of so101_manipulation, run as scripts (their last output line is the result):
// so101_fast_pick (the selected cube to the fast target, ~3 s, no refine / trim / contact watch) and
// so101_topple (knock over the stack that holds the selected cube).
constexpr const char * TOPPLE_DIRS[] = {"mid", "out", "in", "left", "right"};
bool fast_move_selected(State & state, TaskRunner & tasks);
// the same scripts with explicit arguments (the queue): cube number, target [m], direction index
bool start_fast(TaskRunner & tasks, int cube, float x, float y);
// so101_push: slides the cube to the same target over the table, not gripped
bool push_selected(State & state, TaskRunner & tasks);
bool start_push(TaskRunner & tasks, int cube, float x, float y);
// so101_showcase.py --go: a 32 s choreography, FAST moves (two loops)
bool start_show(TaskRunner & tasks);
bool start_knock(TaskRunner & tasks, int cube, int dir, bool top_only);
// so101_topple's push direction (unit xy) for a stack at (x, y), TOPPLE_DIRS[dir]
void topple_direction(float x, float y, int dir, float & dx, float & dy);
// How freely the pick node can grasp a cube whose nearest neighbour (centre to centre, cm) is this far:
// 2 clear (>= 6 cm), 1 tight (4-6 cm: depends on the closing direction), 0 blocked (< 4 cm).
// From 2026-12-11: refusals at 3.2-5.9 cm, grasps at 3.2-4.9 cm, so only a rough guide.
int pick_clearance(float nearest_cm);
bool knock_over_selected(State & state, TaskRunner & tasks);

// The controls for the present selection: PICK K<n>, or PLACE HERE / STACK ON with the yaw.
// Fills the width it is given. `compact`: the 3D view's popup, without KNOCK OVER.
void draw_cube_actions(State & state, TaskRunner & tasks, const CubeUi & ui, bool compact);
// The CUBES section of the TASKS panel: pick node, camera, holding, warnings, the actions.
void draw_cube_section(State & state, TaskRunner & tasks);
// Why LOOK cannot run now, or nullptr.
const char * look_blocked(const CubeUi & ui);
void draw_fast_calibration(State & state, TaskRunner & tasks);

}  // namespace so101_dashboard
