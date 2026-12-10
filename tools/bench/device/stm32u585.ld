/* STM32U585AI (STEVAL-STWINBX1): 2 MB of flash; SRAM1, SRAM2, and SRAM3
   are contiguous, 768 KB in all. */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 2048K
  RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 768K
}
INCLUDE sections.ld
