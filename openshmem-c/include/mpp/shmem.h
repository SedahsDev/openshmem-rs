/*
 * mpp/shmem.h -- the OpenSHMEM C header under its historical <mpp/shmem.h>
 * path. The mpp header directory is deprecated since 1.1, and 1.4 still
 * requires it (backmatter.tex, "Header Directory: mpp": implementations
 * "must provide all OpenSHMEM-specified header files from the mpp header
 * directory"). It only includes <shmem.h>; it defines and
 * declares nothing itself, so it needs no include guard of its own
 * (openshmem-c/tools/header_namespace.py checks that). The Fortran
 * <mpp/shmem.fh> is not provided: the conformance claim is C only.
 */
#include <shmem.h>
