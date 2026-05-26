## 2023-10-24 - Vectorize block variance calculation for ~40x speedup
**Learning:** Computing variance over blocks using nested `for` loops in Python is extremely slow. By reshaping the image array into block dimensions, swapping axes, and computing `np.var(..., axis=(2, 3))`, we can achieve a ~40x speedup.
**Action:** Always look for opportunities to vectorize array operations using Numpy or Pytorch instead of manual nested loops.
