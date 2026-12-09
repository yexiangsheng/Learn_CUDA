#ifndef __MARCO_H__
#define __MARCO_H__

#define CHECK(call)                                     \
  do {                                                  \
    cudaError_t err = (call);                           \
    if (err != cudaSuccess) {                           \
      fprintf(stderr, "CUDA error %s @ %s:%d\n",        \
          cudaGetErrorString(err), __FILE__, __LINE__); \
      return 1;                                         \
    }                                                   \
  } while (0)

#endif
