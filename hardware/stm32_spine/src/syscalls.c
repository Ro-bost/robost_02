/* C library system calls. The firmware has no files; snprintf pulls in newlib's stdio, which
 * refers to these. Defining them here keeps the link free of libnosys' warning stubs. */
#include <errno.h>
#include <sys/stat.h>

int _close(int fd);
int _lseek(int fd, int offset, int whence);
int _read(int fd, char* buf, int n);
int _write(int fd, const char* buf, int n);
int _fstat(int fd, struct stat* st);
int _isatty(int fd);

int _close(int fd) {
  (void)fd;
  errno = EBADF;
  return -1;
}

int _lseek(int fd, int offset, int whence) {
  (void)fd;
  (void)offset;
  (void)whence;
  errno = ESPIPE;
  return -1;
}

int _read(int fd, char* buf, int n) {
  (void)fd;
  (void)buf;
  (void)n;
  errno = EBADF;
  return -1;
}

int _write(int fd, const char* buf, int n) {
  (void)fd;
  (void)buf;
  (void)n;
  errno = EBADF;
  return -1;
}

int _fstat(int fd, struct stat* st) {
  (void)fd;
  st->st_mode = S_IFCHR;
  return 0;
}

int _isatty(int fd) {
  (void)fd;
  return 1;
}
