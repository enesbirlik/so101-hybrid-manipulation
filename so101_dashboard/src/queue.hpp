// The task queue: steps written like the CLI ("pick 52", "place 20 -18", "stack 57", "fast 53 17 6",
// "push 53 20 5", "knock 51 mid top", "look"), run one after the other through the TaskRunner. A failed step stops it.
// GUI thread only (no lock); the steps can be saved to and loaded from a text file.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "ros_link.hpp"

namespace so101_dashboard
{

class TaskRunner;

struct QueueStep
{
  enum class Kind {Pick, Place, Stack, Fast, Push, Knock, Look};
  Kind kind = Kind::Look;
  int cube = -1;        // pick / stack (the cube below) / fast / push / knock
  float x = 0, y = 0;   // place / fast / push target [m]
  float yaw = NAN;      // place: cube yaw [deg], NaN = any
  int dir = 0;          // knock: index into TOPPLE_DIRS
  bool top = false;     // knock: top level only
  bool drag = false;    // from a cube dragged and dropped (queue_move)
  std::string text() const;   // as it would be typed
};

// One step from a line; false (and why) when it does not parse.
bool parse_step(const std::string & line, QueueStep & out, std::string & why);

// Starts the next step whenever no task runs; call once per frame, the panel open or not.
void run_queue(State & state, TaskRunner & tasks);
// The QUEUE panel.
void draw_queue(State & state, TaskRunner & tasks, bool * open);
// Adds a step (the "+Q" buttons of the cube actions).
void queue_add(const QueueStep & step);
// Drag and drop: may a dragged cube be moved now? Empty, or why not. state.mutex held.
std::string move_blocked(const State & state);
// Picks `cube` and puts it on the table at (x, y), or on top of cube `on` (>= 0), or pushes it to (x, y): starts now, or after the
// moves already queued. Only when move_blocked() is empty. state.mutex held.
void queue_move(const State & state, int cube, int on, float x, float y, bool push);
// The dragged moves not finished yet, in order, for drawing: the cube and where its bottom goes.
struct PendingMove
{
  int cube = -1;
  float x = 0, y = 0, z = 0;
  bool push = false;
};
std::vector<PendingMove> pending_moves(const std::map<int, TrackedCube> & cubes, float table_top);
// RUN (from the first step not done yet); the test hook's queue_run
void queue_start(const State & state);

}  // namespace so101_dashboard
