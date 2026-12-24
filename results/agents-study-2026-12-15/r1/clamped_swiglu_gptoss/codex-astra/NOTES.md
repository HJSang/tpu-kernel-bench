The Pallas kernel streams 512 full rows at a time. It transposes 640-column strips in VMEM so each 32-bit word contains one gate/up pair. Shifts and masks recover both values exactly. The sigmoid runs in float32 on a bf16-rounded argument. The sigmoid result, gate product, shifted up value and final product all round to bf16.

The scanner passed, and the CPU harness passed all four odd-row inputs. All three shapes passed TPU7x lowering and offline compilation with JAX 0.12.1 and libtpu 0.0.53.1. Both timed shapes used 16.9 MiB of scoped VMEM and zero temporary HBM. The final transpose compiled to a bitcast.

I estimate about 3× speedup at 8,192 rows and 3–4× at 32,768 rows. One input read and one output write replace the baseline's padding, separate strided extractions and layout copies. The larger grid amortizes pipeline startup. Strided output bandwidth and DMA overlap are uncertain. No TPU was available to measure speed or check device numerics.
