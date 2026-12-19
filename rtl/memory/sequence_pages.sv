// Standalone per-layer page manager. A page contains eight opaque token
// slices. Drive slices in lockstep for wider state. The memory port is a
// block transaction: done accepts the write or supplies the read result.
// Host fills the ID FIFO once after reset. Closing an owner recycles IDs.
module sequence_pages #(
    parameter integer W=32, SID=2, PID=6, LOG_DEPTH=4
) (
    input wire clk, reset,
    input wire seed_valid, input wire [PID-1:0] seed_id,
    output wire seed_ready,
    input wire valid, output wire ready,
    input wire [3:0] op, input wire [SID-1:0] id, dest,
    input wire [31:0] position, window_size,
    input wire [W-1:0] token,
    output reg done, error, output reg [W-1:0] result,
    output wire mem_valid, mem_write, mem_prefetch,
    output reg [PID-1:0] mem_page, output wire [8*W-1:0] mem_wdata,
    input wire mem_done, mem_error, input wire [8*W-1:0] mem_rdata,
    output wire ddr_valid, ddr_write,
    output wire [SID+LOG_DEPTH-1:0] ddr_page,
    output wire [8*W-1:0] ddr_wdata,
    input wire ddr_done, ddr_error, input wire [8*W-1:0] ddr_rdata
);
    localparam integer N=1<<SID, P=1<<PID, D=1<<LOG_DEPTH;
    localparam [3:0] OPEN=0, CLOSE=1, APPEND=2, COMMIT=3,
                     ROLLBACK=4, READ=5, COPY=6, MOVE=7, PREFETCH=8;
    localparam [3:0] IDLE=0, STORE=1, FETCH=2, SHARE=3, RELEASE=4,
                     SAVE_READ=5, SAVE_WRITE=6, LOAD_READ=7, LOAD_WRITE=8;
    reg [3:0] state;
    reg [N-1:0] spilled;
    reg [8*W-1:0] buffer;
    reg saving, warming, cached;
    reg [PID-1:0] cache_id;
    reg [8*W-1:0] cache_data;
    wire [PID-1:0] lookup;
    wire [PID-1:0] reserve;
    reg [N-1:0] live;
    reg [31:0] base [0:N-1], window [0:N-1];
    reg [LOG_DEPTH:0] pages [0:N-1];
    reg [PID-1:0] mapping [0:N*D-1];
    reg [SID:0] refs [0:P-1];
    reg [PID-1:0] fifo [0:P-1];
    reg [PID-1:0] rd, wr;
    reg [PID:0] free_count;
    reg [P-1:0] seeded;
    reg [15*W-1:0] tail [0:N-1];
    reg [3:0] used [0:N-1], committed [0:N-1];
    reg [SID-1:0] src, dst;
    reg [LOG_DEPTH:0] cursor;
    reg [2:0] offset;
    wire [31:0] flushed = base[id] + pages[id] * 8;
    wire [31:0] length = flushed + used[id];
    wire [31:0] oldest = window[id] != 0 && length > window[id] ? length-window[id] : 0;
    wire [PID-1:0] current = mapping[src*D+cursor];
    assign lookup = mapping[id*D+((position-base[id])>>3)%D];
    assign mem_prefetch = state == FETCH && warming;
    assign seed_ready = state == IDLE && !seeded[seed_id] && free_count < P;
    assign ready = state == IDLE && !seed_valid;
    // Reserve without popping until the entire restore succeeds. A failed
    // transfer can be retried without a leaked page or a partial mapping.
    assign reserve = rd + PID'(cursor);
    assign ddr_valid = state == SAVE_WRITE || state == LOAD_READ;
    assign ddr_write = state == SAVE_WRITE;
    assign ddr_page = {src, cursor[LOG_DEPTH-1:0]};
    assign ddr_wdata = buffer;
    assign mem_valid = state == FETCH || state == STORE || state == SAVE_READ || state == LOAD_WRITE;
    assign mem_write = state == STORE || state == LOAD_WRITE;
    assign mem_wdata = state == LOAD_WRITE ? buffer : tail[src][8*W-1:0];

    task automatic finish(input bit failed);
        begin
            done <= 1;
            error <= failed;
            state <= IDLE;
        end
    endtask

    task automatic release_page(input [PID-1:0] page);
        begin
            refs[page] <= refs[page] - 1'b1;
            if (refs[page] == 1) begin
                fifo[wr] <= page;
                wr <= wr + 1'b1;
                free_count <= free_count + 1'b1;
            end
        end
    endtask

    integer i;
    always @(posedge clk) begin
        done <= 0;
        error <= 0;
        if (reset) begin
            cached <= 0;
            live <= 0;
            spilled <= 0;
            seeded <= 0;
            free_count <= 0;
            rd <= 0;
            wr <= 0;
            state <= IDLE;
        end else begin
            if (mem_write && mem_valid && mem_page == cache_id) cached <= 0;
            case (state)
                IDLE: if (seed_valid && seed_ready) begin
                    seeded[seed_id] <= 1;
                    fifo[wr] <= seed_id;
                    wr <= wr + 1'b1;
                    free_count <= free_count + 1'b1;
                end else if (valid && ready) begin
                    src <= id;
                    dst <= dest;
                    cursor <= 0;
                    saving <= 0;
                    if (op == OPEN && !live[id] && window_size <= (D-1)*8) begin
                        live[id] <= 1;
                        base[id] <= 0;
                        window[id] <= window_size;
                        pages[id] <= 0;
                        used[id] <= 0;
                        committed[id] <= 0;
                        tail[id] <= 0;
                        finish(0);
                    end else if (!live[id]) finish(1);
                    else if (spilled[id] && op != MOVE && op != CLOSE) finish(1);
                    else case (op)
                        CLOSE: if (spilled[id]) begin
                            live[id] <= 0;
                            spilled[id] <= 0;
                            finish(0);
                        end else state <= RELEASE;
                        MOVE: if (dest > 1 || dest[0] != spilled[id] ||
                                  used[id] != committed[id] ||
                                  (spilled[id] && free_count < pages[id])) finish(1);
                        else if (pages[id] == 0) begin
                            spilled[id] <= !spilled[id];
                            finish(0);
                        end else if (spilled[id]) state <= LOAD_READ;
                        else begin
                            mem_page <= mapping[id*D];
                            state <= SAVE_READ;
                        end
                        APPEND: if (used[id]-committed[id] == 8 || length == 32'hffffffff ||
                                    (window[id] == 0 && length >= D*8)) finish(1);
                            else begin
                                tail[id][used[id]*W +: W] <= token;
                                used[id] <= used[id]+1'b1;
                                finish(0);
                            end
                        ROLLBACK: begin
                            used[id] <= committed[id];
                            finish(0);
                        end
                        COMMIT: if (used[id] < 8) begin
                            committed[id] <= used[id];
                            finish(0);
                        end else if (free_count == 0) finish(1);
                        else begin
                            mem_page <= fifo[rd];
                            state <= STORE;
                        end
                        READ, PREFETCH: if (position < oldest || position >= length) finish(1);
                        else if (position >= flushed) begin
                            result <= tail[id][(position-flushed)*W +: W];
                            finish(0);
                        end else if (cached && cache_id == lookup) begin
                            result <= cache_data[position[2:0]*W +: W];
                            finish(0);
                        end else begin
                            warming <= op == PREFETCH;
                            mem_page <= lookup;
                            offset <= position[2:0];
                            state <= FETCH;
                        end
                        COPY: if (live[dest] || used[id] != committed[id]) finish(1);
                        else state <= SHARE;
                        default: finish(1);
                    endcase
                end
                STORE: if (mem_done) begin
                    if (!mem_error) begin
                        rd <= rd + 1'b1;
                        free_count <= free_count - 1'b1;
                        refs[mem_page] <= 1;
                        tail[src] <= tail[src] >> (8*W);
                        used[src] <= used[src]-8;
                        committed[src] <= used[src]-8;
                        if (pages[src] == D) begin
                            // WINDOW reserves an extra block so the dropped
                            // page is outside every legal read, even on rollback.
                            release_page(mapping[src*D]);
                            if (refs[mapping[src*D]] == 1) free_count <= free_count;
                            for (i=1; i<D; i=i+1) mapping[src*D+i-1] <= mapping[src*D+i];
                            mapping[src*D+D-1] <= mem_page;
                            base[src] <= base[src]+8;
                        end else begin
                            mapping[src*D+pages[src]] <= mem_page;
                            pages[src] <= pages[src]+1'b1;
                        end
                    end
                    finish(mem_error);
                end
                FETCH: if (mem_done) begin
                    if (!mem_error) begin
                        result <= mem_rdata[offset*W +: W];
                        if (warming) begin
                            cache_id <= mem_page;
                            cache_data <= mem_rdata;
                            cached <= 1;
                        end
                    end
                    finish(mem_error);
                end
                SAVE_READ: if (mem_done) begin
                    if (mem_error) finish(1);
                    else begin
                        buffer <= mem_rdata;
                        state <= SAVE_WRITE;
                    end
                end
                SAVE_WRITE: if (ddr_done) begin
                    if (ddr_error) finish(1);
                    else if (cursor+1 == pages[src]) begin
                        cursor <= 0;
                        saving <= 1;
                        state <= RELEASE;
                    end else begin
                        cursor <= cursor+1'b1;
                        mem_page <= mapping[src*D+cursor+1];
                        state <= SAVE_READ;
                    end
                end
                LOAD_READ: if (ddr_done) begin
                    if (ddr_error) finish(1);
                    else begin
                        buffer <= ddr_rdata;
                        mem_page <= fifo[reserve];
                        state <= LOAD_WRITE;
                    end
                end
                LOAD_WRITE: if (mem_done) begin
                    if (mem_error) finish(1);
                    else begin
                        refs[mem_page] <= 1;
                        mapping[src*D+cursor] <= mem_page;
                        if (cursor+1 == pages[src]) begin
                            rd <= rd + PID'(pages[src]);
                            free_count <= free_count - pages[src];
                            spilled[src] <= 0;
                            finish(0);
                        end else begin
                            cursor <= cursor+1'b1;
                            state <= LOAD_READ;
                        end
                    end
                end
                SHARE: if (cursor < pages[src]) begin
                    mapping[dst*D+cursor] <= current;
                    refs[current] <= refs[current]+1'b1;
                    cursor <= cursor+1'b1;
                end else begin
                    live[dst] <= 1;
                    pages[dst] <= pages[src];
                    base[dst] <= base[src];
                    window[dst] <= window[src];
                    used[dst] <= used[src];
                    committed[dst] <= committed[src];
                    tail[dst] <= tail[src];
                    finish(0);
                end
                RELEASE: if (cursor < pages[src]) begin
                    release_page(current);
                    cursor <= cursor+1'b1;
                end else begin
                    if (saving) spilled[src] <= 1;
                    else live[src] <= 0;
                    finish(0);
                end
                default: finish(1);
            endcase
        end
    end
endmodule
