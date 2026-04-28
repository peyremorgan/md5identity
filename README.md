# md5 fixed-point sieve

This toy project is an attempt at solving the [md5(x)=x challenge](https://www.olegkikin.com/md5game/), mostly as a motivation to learn the basics of GPGPU programming.


## Requirements

- CUDA 11.0 or higher
- CMake 3.18 or higher
- C++ compiler with C++17 support
- A CUDA-capable GPU (compute capability 5.0 or higher)

A devcontainer configuration is included in this repository. You can use VS Code with the Dev Containers extension to build and run this project in a containerized environment with all dependencies pre-configured.

## Building

### Using Make (recommended)

```bash
make build
```

This will configure the project with CMake and compile both the main executable and tests.

### Using CMake directly

```bash
cmake --preset default
cmake --build build
```

### Build options

- **Clean build**: `make clean`
- **Lint and strict compilation**: `make lint` (enables `-Werror` for stricter checking)

## Running

### Run tests

```bash
make test
```

This executes the MD5 test suite to verify functionality.

Alternatively, run tests directly:

```bash
./build/md5_tests
```

### Run the MD5 sieve

```bash
./build/md5sieve [options]
```

**Options:**
- `--difficulty N`: Set the difficulty level (default: 16) - lower values search faster but for shorter matches
- `--threads N`: Number of threads per block (default: 256)
- `--candidates N`: Number of candidates per iteration (default: 20)
- `--help`: Display usage information
- `--version`: Display version information

**Example:**
```bash
./build/md5sieve --difficulty 12 --threads 512
```

The program searches for MD5 fixed points (values where md5(x) = x) and reports matches as they are found. Press Ctrl+C to stop the search.

