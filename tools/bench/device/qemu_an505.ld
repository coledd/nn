/* QEMU mps2-an505, which starts in the secure state with its vector table
   at 0x10000000: the secure aliases of its 4 MB SSRAM1 (for flash) and of
   SSRAM2 and SSRAM3 (2 MB each, contiguous, for RAM). RAM is cut to the
   STM32U585's 768 KB, so a model that wouldn't fit on the board doesn't
   fit here either. */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x10000000, LENGTH = 4096K
  RAM   (rwx) : ORIGIN = 0x38000000, LENGTH = 768K
}
INCLUDE sections.ld
