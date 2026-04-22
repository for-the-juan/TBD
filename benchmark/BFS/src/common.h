#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <float.h>
#include <inttypes.h>
#include <string.h>
#include <assert.h>
#include <stdint.h>
#include <sys/time.h>
#include <libgen.h>
#include <getopt.h> // Required if using -std=cXX
#include <unistd.h>
#include <iostream>
#include <algorithm>
#include <limits.h>
#include <omp.h>
#include <cstdlib> // For malloc, realloc, and free
#include <cstring> // For memmove

#ifndef SPMV
#define SPMV 0
#endif

#ifndef SORT_BY_COLIDX
#define SORT_BY_COLIDX 1
#endif

#ifndef BITMAP
#define BITMAP 1
#endif

#ifndef DIRECTED
#define DIRECTED 0
#endif

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#ifndef WARP_PER_BLOCK
#define WARP_PER_BLOCK 8
#endif

#ifndef SLICE_SIZE
#define SLICE_SIZE 8
#endif

#ifndef MASK_TYPE
#define MASK_TYPE unsigned int
#endif

#ifndef X_TYPE
#define X_TYPE unsigned int
#endif

#ifndef NODE_TYPE
#define NODE_TYPE int
#endif

#ifndef EDGE_TYPE
#define EDGE_TYPE long long int
#endif

#ifndef ISMASK
#define ISMASK 1
#endif

#ifndef MAX_ROWS_PER_SLICE
#define MAX_ROWS_PER_SLICE 128
#endif

#endif
