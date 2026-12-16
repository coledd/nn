/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// main() for a desktop test program built for a Cortex-M33 in QEMU.
// tools/bench/device's startup code calls main() with no arguments, so
// the test's own main() is compiled as test_main() (-Dmain=test_main),
// and this gives it the argv[0] its summary line is named after.

#ifndef TEST_NAME
#error "build with -DTEST_NAME=\"<the program's name>\""
#endif

int test_main(int argc, char *argv[]);

int main(void)
{
  char name[] = TEST_NAME;
  char *argv[] = {name, 0};
  return test_main(1, argv);
}
