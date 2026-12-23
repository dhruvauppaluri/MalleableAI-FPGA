// Host, command ring, DMA and lanes all use one 34-bit logical address (16 GB).
// Lane i serves the logical chunks with address[14:12] = i, so its chunks are
// packed into lane i's own 2 GB of HBM: four pseudo-channels next to its port.
// An AXI burst never crosses 4 KB, so mapping the start address maps the burst.
function automatic [33:0] f2_physical(input [33:0] logical);
    f2_physical = {logical[14:12], logical[33:15], logical[11:0]};
endfunction
