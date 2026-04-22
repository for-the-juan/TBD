ROOT := ..
include $(ROOT)/config.mk

CFLAGS = -O3
LDFLAGS = -lnvidia-ml

TARGET = power_monitor
SRCS = power_monitor.cu
OBJS = $(SRCS:.cu=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(OBJS) -o $(TARGET) $(LDFLAGS) $(BASE_NVCC_FLAGS)

%.o: %.cu
	$(NVCC) $(CFLAGS) -DGPU_INDEX=$(GPU_INDEX) -c $< -o $@ $(BASE_NVCC_FLAGS)

clean:
	rm -f $(OBJS) $(TARGET)

run: $(TARGET)
	./$(TARGET)
