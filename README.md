# Special Recruitment Test Cases Genearation Suite

## EBNN MNIST

## MiBench

MiBench is a free, commercially representative embedded benchmark suite. It is intended for use by both academia and industry to evaluate the performance of embedded systems.

We have three test cases in this repository:

### QSort

This test case uses the sorting algorithm to sort a list of 3D points based on their distance from the origin.

- **Input**: `list[array[int32, 3]]`, with the maximum length of the list bounded by the micro-ROS message size limit (2KiB).
- **Output**: `list[array[int32, 3]]`, the sorted list of 3D points.

**Difficulty**:
1. **Worst-case time complexity**: Examinees may copy and paste MiBench's implementation. The worst-case time complexity of `qsort` can be inadvertently triggered by interleaving the even and odd indices of the sorting array. This can lead to unbalanced partitions, resulting in an $O(n^2)$ time complexity.
2. **Integer overflow**: Calculating `pow(x, 2) + pow(y, 2) + pow(z, 2)` may exceed the `int32` limit. Examinees need to use `int64` or floating-point types to store intermediate results to avoid overflow.

> **Note**: To simplify judging, the QSort test case's input format is reused. The list of 3D points is serialized into a byte array. Examinees need to port the MiBench CRC32 implementation and correctly serialize the input data.

### CRC32

CRC32 (Cyclic Redundancy Check) is a popular checksum algorithm used to detect errors in data transmission and storage. This test case computes the CRC32 checksum of a given input byte array, helping the host verify the correctness of data transmission to/from the microcontroller.

- **Input**: `list[array[int32, 3]]` serialized as bytes (same test cases as QSort).
- **Output**: `uint32`, the CRC32 checksum of the serialized byte array.

**Difficulty**:
- Correctly serializing the input data into a byte array.
- Porting the MiBench CRC32 implementation. The original code reads data from files, so examinees need to modify it to read from the ROS message buffer.

### SHA

SHA0 (Secure Hash Algorithm 0) is a cryptographic hash function that produces a 160-bit (20-byte) hash value from an input message. This test case expects examinees to digitally sign the data using SHA0 to prove that the data has not been tampered with during transmission. Although SHA0 is not considered secure for cryptographic purposes, it is still useful for educational purposes and legacy systems.

- **Input**: `list[array[int32, 3]]` serialized as bytes (same test cases as QSort).
- **Output**: `array[uint8, 20]`, the SHA0 hash signature of the serialized byte array.

**Difficulty**:
- Same as CRC32: correctly serializing the data and porting from file I/O to the ROS message buffer.
- Understanding compile-time constants that affect SHA behavior, such as endianness.
