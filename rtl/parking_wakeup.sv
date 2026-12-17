// Event-driven parking wake-up: magnetometer threshold, gated second sensor
module parking_wakeup(input logic clk, rst_n, input logic [15:0] mag, input logic [15:0] thresh, output logic wake, vacant);
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin wake<=0; vacant<=1; end
    else begin wake <= (mag > thresh); vacant <= (mag <= thresh); end
  end
endmodule
