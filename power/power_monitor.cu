#include <stdio.h>
#include <stdlib.h>
#include <nvml.h>
#include <sys/time.h>
#include <time.h>
#include <string.h>
#include <sys/stat.h>

#ifndef GPU_INDEX
#define GPU_INDEX 0   
#endif

// 清空指定文件夹中的 time.txt 和 power.txt 文件
void clear_time_file(const char *folder)
{
    char filename[256];
    
    // 构造 time.txt 路径
    snprintf(filename, sizeof(filename), "%s/time.txt", folder);
    FILE *file = fopen(filename, "w"); // "w" 模式会清空文件
    if (!file)
    {
        perror("Failed to clear time.txt");
        return;
    }
    fclose(file);
    
    // 构造 power.txt 路径
    snprintf(filename, sizeof(filename), "%s/power.txt", folder);
    file = fopen(filename, "w"); // "w" 模式会清空文件
    if (!file)
    {
        perror("Failed to clear power.txt");
        return;
    }
    fclose(file);
}

// 优化后的 process_time_file：若文件大小未变则直接返回
inline void process_time_file(int *count, long *file_pos, const char *folder)
{
    char filename[256];
    snprintf(filename, sizeof(filename), "%s/time.txt", folder);
    
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        perror("Failed to open time.txt");
        return;
    }
    // 检查文件大小
    struct stat st;
    if (fstat(fileno(file), &st) == 0)
    {
        if (st.st_size == *file_pos)
        {
            fclose(file);
            return; // 没有新内容
        }
    }

    fseek(file, *file_pos, SEEK_SET); // 定位到上次读取位置

    char line[128];
    while (fgets(line, sizeof(line), file) != NULL)
    {
        // 检查时间戳格式（以 '[' 开头）
        if (line[0] == '[')
        {
            (*count)++;
        }
    }
    *file_pos = ftell(file); // 更新文件位置
    fclose(file);
}

int main(int argc, char *argv[])
{
    // 检查是否提供了文件夹名称参数
    if (argc < 2)
    {
        printf("Usage: %s <folder_name>\n", argv[0]);
        return 1;
    }

    const char *folder = argv[1];

    // 程序开始时清空 time.txt 和 power.txt 文件
    clear_time_file(folder);

    nvmlReturn_t result;
    nvmlDevice_t device;
    unsigned int power;

    // 初始化 NVML
    result = nvmlInit();
    if (result != NVML_SUCCESS)
    {
        fprintf(stderr, "Failed to initialize NVML: %s\n", nvmlErrorString(result));
        return 1;
    }

    result = nvmlDeviceGetHandleByIndex(GPU_INDEX, &device);
    if (result != NVML_SUCCESS)
    {
        fprintf(stderr, "Failed to get GPU handle: %s\n", nvmlErrorString(result));
        nvmlShutdown();
        return 1;
    }
    char name[128];
    if (nvmlDeviceGetName(device, name, sizeof(name)) == NVML_SUCCESS)
    printf("GPU Name: %s\n", name);
    // 构造 power.txt 文件路径
    char power_filename[256];
    snprintf(power_filename, sizeof(power_filename), "%s/power.txt", folder);
    FILE *power_file = fopen(power_filename, "a");
    if (!power_file)
    {
        perror("Failed to open power.txt");
        nvmlShutdown();
        return 1;
    }

    int count = 0;
    long file_pos = 0;

    while (1)
    {
        process_time_file(&count, &file_pos, folder);

        if (count % 2 == 1)
        {
            int loop_count = 0;
            struct timeval session_start, session_now, session_end;
            // 记录当前会话起始时间
            gettimeofday(&session_start, NULL);

            while (1)
            {
                gettimeofday(&session_now, NULL);

                result = nvmlDeviceGetPowerUsage(device, &power);
                if (result == NVML_SUCCESS)
                {
                    // 计算相对于会话起始时间的相对时间（单位：us）
                    long delta_us = (session_now.tv_sec - session_start.tv_sec) * 1000000L +
                                    (session_now.tv_usec - session_start.tv_usec);
                    fprintf(power_file, "[%ld] %u\n", delta_us, power);
                    fflush(power_file);
                }

                loop_count++;

                process_time_file(&count, &file_pos, folder);
                if (count % 2 == 0)
                {
                    fprintf(power_file, "end\n");
                    fflush(power_file);
                    break;
                }
            }

            gettimeofday(&session_end, NULL);
            double total_time_us = (session_end.tv_sec - session_start.tv_sec) * 1e6 +
                                   (session_end.tv_usec - session_start.tv_usec);
            if (loop_count > 0)
            {
                printf("Average loop time: %.3f us\n", total_time_us / loop_count);
            }
        }
    }

    fclose(power_file);
    nvmlShutdown();
    return 0;
}
