// Host, command ring, DMA and lanes all use one 34-bit logical address (16 GB).
// Logical 4 KB chunks rotate over the 32 pseudo-channels of 512 MB. The low three
// chunk bits pick a lane, so lane i keeps to its own 2 GB: the four
// pseudo-channels next to its port. An aligned 128 KB block puts one chunk in
// every pseudo-channel, which is how weights reach all ports at once (ADR-0018).
// An AXI burst never crosses 4 KB, so mapping the start address maps the burst.
function automatic [33:0] f2_physical(input [33:0] logical);
    f2_physical = {logical[14:12], logical[16:15], logical[33:17], logical[11:0]};
endfunction
