#pragma once

#include <iostream>

#define PROPAGATES_NONE 0
#define PROPAGATES_ACTMIN 1
#define PROPAGATES_ACTMAX 2
#define PROPAGATES_BOTH 3

#define propagation_set_actmin(flag) ((flag) |= PROPAGATES_ACTMIN)
#define propagation_set_actmax(flag) ((flag) |= PROPAGATES_ACTMAX)
#define propagation_set_both(flag) ((flag) = PROPAGATES_BOTH)
#define propagation_reset(flag) ((flag) = PROPAGATES_NONE)

#define propagates_actmin(flag) ((flag) & PROPAGATES_ACTMIN)
#define propagates_actmax(flag) ((flag) & PROPAGATES_ACTMAX)
#define propagates_none(flag) ((flag) & PROPAGATES_NONE)
