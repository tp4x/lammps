// Opt-in OBMD style with fewer atomic particle-deletion collectives.
#ifdef FIX_CLASS
// clang-format off
FixStyle(obmd/opt, FixObmdMerged)
// clang-format on
#else
#include "fix_obmd.h"
#endif
