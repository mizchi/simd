///|
#borrow(a, b, out)
extern "C" fn simd_add_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_add_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_sub_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_sub_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_mul_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_mul_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_min_elem_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_min_elem_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_max_elem_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_max_elem_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_saxpy_ffi(
  k : Int32,
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_saxpy_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_add_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_add_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_sub_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_sub_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_mul_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_mul_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_div_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_div_f64_ffi"

///|
#borrow(a, out)
extern "C" fn simd_sqrt_f64_ffi(
  a : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_sqrt_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_min_elem_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_min_elem_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_max_elem_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  out : FixedArray[Double],
  len : Int32,
) -> Unit = "simd_max_elem_f64_ffi"

///|
#borrow(arr)
extern "C" fn simd_sum_f64_ffi(arr : FixedArray[Double], len : Int32) -> Double = "simd_sum_f64_ffi"

///|
#borrow(a, b)
extern "C" fn simd_dot_f64_ffi(
  a : FixedArray[Double],
  b : FixedArray[Double],
  len : Int32,
) -> Double = "simd_dot_f64_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_add_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_add_f32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_mul_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_mul_f32_ffi"

///|
#borrow(arr)
extern "C" fn simd_sum_f32_ffi(arr : FixedArray[Byte], n : Int32) -> Float = "simd_sum_f32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_sub_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_sub_f32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_div_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_div_f32_ffi"

///|
#borrow(a, out)
extern "C" fn simd_sqrt_f32_ffi(
  a : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_sqrt_f32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_min_elem_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_min_elem_f32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_max_elem_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  out : FixedArray[Byte],
  n : Int32,
) -> Unit = "simd_max_elem_f32_ffi"

///|
#borrow(a, b)
extern "C" fn simd_dot_f32_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  n : Int32,
) -> Float = "simd_dot_f32_ffi"

///|
#borrow(a, b)
extern "C" fn simd_dot_f64_range_ffi(
  a : FixedArray[Double],
  a_off : Int32,
  b : FixedArray[Double],
  b_off : Int32,
  k : Int32,
) -> Double = "simd_dot_f64_range_ffi"

///|
#borrow(a, b_t, c)
extern "C" fn simd_matmul_f64_tile_ffi(
  a : FixedArray[Double],
  b_t : FixedArray[Double],
  c : FixedArray[Double],
  m : Int32,
  k : Int32,
  n : Int32,
) -> Unit = "simd_matmul_f64_tile_ffi"

///|
#borrow(a, out)
extern "C" fn simd_neg_i32_ffi(
  a : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_neg_i32_ffi"

///|
#borrow(a, out)
extern "C" fn simd_abs_i32_ffi(
  a : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_abs_i32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_eq_i32_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_eq_i32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_lt_i32_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_lt_i32_ffi"

///|
#borrow(a, b, out)
extern "C" fn simd_gt_i32_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_gt_i32_ffi"

///|
#borrow(mask, a, b, out)
extern "C" fn simd_where_i32_ffi(
  mask : FixedArray[Int32],
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  out : FixedArray[Int32],
  len : Int32,
) -> Unit = "simd_where_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_all_i32_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_all_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_any_i32_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_any_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_sum_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_sum_ffi"

///|
#borrow(a, b)
extern "C" fn simd_dot_product_ffi(
  a : FixedArray[Int32],
  b : FixedArray[Int32],
  len : Int32,
) -> Int32 = "simd_dot_product_ffi"

///|
#borrow(arr)
extern "C" fn simd_min_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_min_ffi"

///|
#borrow(arr)
extern "C" fn simd_max_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_max_ffi"

///|
#borrow(arr)
extern "C" fn simd_prod_i32_ffi(arr : FixedArray[Int32], len : Int32) -> Int32 = "simd_prod_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_count_nonzero_i32_ffi(
  arr : FixedArray[Int32],
  len : Int32,
) -> Int32 = "simd_count_nonzero_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_argmin_i32_ffi(
  arr : FixedArray[Int32],
  len : Int32,
) -> Int32 = "simd_argmin_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_argmax_i32_ffi(
  arr : FixedArray[Int32],
  len : Int32,
) -> Int32 = "simd_argmax_i32_ffi"

///|
#borrow(arr)
extern "C" fn simd_mean_f64_ffi(
  arr : FixedArray[Double],
  len : Int32,
) -> Double = "simd_mean_f64_ffi"

///|
#borrow(arr)
extern "C" fn simd_var_f64_ffi(arr : FixedArray[Double], len : Int32) -> Double = "simd_var_f64_ffi"

///|
#borrow(src, dst)
extern "C" fn simd_memcpy_bytes_ffi(
  src : FixedArray[Byte],
  si : Int32,
  dst : FixedArray[Byte],
  di : Int32,
  len : Int32,
) -> Unit = "simd_memcpy_bytes_ffi"

///|
#borrow(dst)
extern "C" fn simd_memset_bytes_ffi(
  dst : FixedArray[Byte],
  off : Int32,
  len : Int32,
  value : Byte,
) -> Unit = "simd_memset_bytes_ffi"

///|
#borrow(a, b)
extern "C" fn simd_equal_bytes_ffi(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  len : Int32,
) -> Int32 = "simd_equal_bytes_ffi"

///|
#borrow(data)
extern "C" fn simd_find_byte_ffi(
  data : FixedArray[Byte],
  len : Int32,
  needle : Byte,
) -> Int32 = "simd_find_byte_ffi"

///|
#borrow(data)
extern "C" fn simd_count_byte_ffi(
  data : FixedArray[Byte],
  len : Int32,
  needle : Byte,
) -> Int32 = "simd_count_byte_ffi"

///|
#borrow(data)
extern "C" fn simd_popcount_bytes_ffi(
  data : FixedArray[Byte],
  len : Int32,
) -> Int32 = "simd_popcount_bytes_ffi"

///|
#borrow(data)
extern "C" fn simd_is_ascii_ffi(data : FixedArray[Byte], len : Int32) -> Int32 = "simd_is_ascii_ffi"

// `Bytes`-direct bindings to the same C byte kernels. `Bytes` crosses the
// native FFI as a `const uint8_t*` to byte[0] under `#borrow`, identical to
// `FixedArray[Byte]`, so they reuse the existing C symbols.

///|
#borrow(a, b)
extern "C" fn simd_equal_bytes_b_ffi(
  a : Bytes,
  b : Bytes,
  len : Int32,
) -> Int32 = "simd_equal_bytes_ffi"

///|
#borrow(data)
extern "C" fn simd_find_byte_b_ffi(
  data : Bytes,
  len : Int32,
  needle : Byte,
) -> Int32 = "simd_find_byte_ffi"

///|
#borrow(data)
extern "C" fn simd_count_byte_b_ffi(
  data : Bytes,
  len : Int32,
  needle : Byte,
) -> Int32 = "simd_count_byte_ffi"

///|
#borrow(data)
extern "C" fn simd_is_ascii_b_ffi(data : Bytes, len : Int32) -> Int32 = "simd_is_ascii_ffi"

///|
#borrow(haystack, needle)
extern "C" fn simd_find_bytes_b_ffi(
  haystack : Bytes,
  hlen : Int32,
  needle : Bytes,
  nlen : Int32,
) -> Int32 = "simd_find_bytes_ffi"

///|
#borrow(data)
extern "C" fn simd_rfind_byte_b_ffi(
  data : Bytes,
  len : Int32,
  needle : Byte,
) -> Int32 = "simd_rfind_byte_ffi"

///|
#borrow(data)
extern "C" fn simd_to_lower_ascii_ffi(
  data : FixedArray[Byte],
  len : Int32,
) -> Unit = "simd_to_lower_ascii_ffi"

///|
#borrow(data)
extern "C" fn simd_to_upper_ascii_ffi(
  data : FixedArray[Byte],
  len : Int32,
) -> Unit = "simd_to_upper_ascii_ffi"

///|
#borrow(data)
extern "C" fn simd_first_non_ascii_chunk_ffi(
  data : FixedArray[Byte],
  len : Int32,
) -> Int32 = "simd_first_non_ascii_chunk_ffi"

///|
#borrow(data)
extern "C" fn simd_adler32_ffi(data : FixedArray[Byte], len : Int32) -> UInt32 = "simd_adler32_ffi"
