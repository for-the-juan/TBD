#ifndef UTILS_HASH_H
#define UTILS_HASH_H


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define SLICE_SIZE 32
#define HASH_SIZE 1048576 // 2^20, a large prime number for hashing

typedef struct {
    int key;
    unsigned int value;
} HashEntry;

typedef struct {
    HashEntry *table;
    int size;
} HashTable;

HashTable* create_hash_table(int size) {
    HashTable *hash_table = (HashTable *)malloc(sizeof(HashTable));
    hash_table->table = (HashEntry *)calloc(size, sizeof(HashEntry));
    hash_table->size = size;
    return hash_table;
}

int hash_function(int key, int size) {
    return key % size;
}

void insert_hash(HashTable *hash_table, int key, unsigned int value) {
    int index = hash_function(key, hash_table->size);
    while (hash_table->table[index].value != 0) {
        if (hash_table->table[index].key == key) {
            hash_table->table[index].value |= value; // Combine the mask
            return;
        }
        index = (index + 1) % hash_table->size;
    }
    hash_table->table[index].key = key;
    hash_table->table[index].value = value;
}

unsigned int get_hash(HashTable *hash_table, int key) {
    int index = hash_function(key, hash_table->size);
    while (hash_table->table[index].value != 0) {
        if (hash_table->table[index].key == key) {
            return hash_table->table[index].value;
        }
        index = (index + 1) % hash_table->size;
    }
    return 0;
}

void free_hash_table(HashTable *hash_table) {
    free(hash_table->table);
    free(hash_table);
}

#endif
