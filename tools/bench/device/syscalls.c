/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// What newlib needs from the system: memory for malloc() and a place for
// printf() to write. There are no files: nn.c's loaders and savers are
// linked in, but the benchmark never calls them, so every file operation
// fails, here rather than in libnosys's stubs, which warn at link time.

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include "board.h"

extern char end, _heap_limit; // from the linker script

void *_sbrk(ptrdiff_t increment)
{
  static char *brk = &end;
  if (increment > &_heap_limit - brk || increment < &end - brk) {
    errno = ENOMEM;
    return (void *)-1;
  }
  char *old = brk;
  brk += increment;
  return old;
}

int _write(int fd, const char *buf, int len)
{
  (void)fd;
  for (int i = 0; i < len; i++) {
    if (buf[i] == '\n')
      board_putc('\r');
    board_putc(buf[i]);
  }
  return len;
}

// A terminal for the console, so printf() line-buffers it.
int _isatty(int fd)
{
  return fd <= 2;
}

int _fstat(int fd, struct stat *st)
{
  if (fd > 2) {
    errno = EBADF;
    return -1;
  }
  st->st_mode = S_IFCHR;
  return 0;
}

// Their arguments go unused.
#pragma GCC diagnostic ignored "-Wunused-parameter"
#define NO_FILES(decl) \
  decl                 \
  {                    \
    errno = ENOSYS;    \
    return -1;         \
  }
NO_FILES(int _open(const char *path, int flags, ...))
NO_FILES(int _close(int fd))
NO_FILES(int _read(int fd, char *buf, int len))
NO_FILES(int _lseek(int fd, int offset, int whence))
NO_FILES(int _link(const char *old, const char *new))
NO_FILES(int _unlink(const char *path))
NO_FILES(int _kill(int pid, int sig))

int _getpid(void)
{
  return 1;
}
