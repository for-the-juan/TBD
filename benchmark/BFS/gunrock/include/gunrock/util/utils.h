#include <stdio.h>


template<typename offset_t>
void exclusive_scan(offset_t *input, int length)
{
    if (length == 0 || length == 1)
        return;
    offset_t old_value, new_value;
    old_value = input[0];
    input[0] = 0;
    for (int i = 1; i < length; i ++)
    {
        new_value = input[i];
        input[i] = old_value + input[i - 1];
        old_value = new_value;
    }
}

template<typename index_t,
         typename offset_t>
int MergeArr(index_t* a, offset_t alen, index_t* b, offset_t blen, index_t* c)
{
	index_t i = 0;
	index_t j = 0;
	index_t k = 0;
	
	while (i != alen && j != blen)
	{
		if (a[i] < b[j])
			c[k++] = a[i++];
		else if(a[i] == b[j])
		{
		    c[k++] = b[j++];
		    i++;
		}
		else
			c[k++] = b[j++];	
	}
	if (i == alen)
	{
		while (j != blen)
		c[k++] = b[j++];
	}
	else
	{
		while (i != alen)
			c[k++] = a[i++];
	}
	return k;
}
