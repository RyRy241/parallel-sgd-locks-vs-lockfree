
#include "dataset.hpp"
#include <sys/stat.h>                          /// [CSC746] stat() for the cache
#include <unistd.h>                            /// [CSC746] getpid()

/**
 * Processes a line of a given file stream.
 *
 * @param[in] lineptr a vector of strings
 * @param[in, out] n length of a given row
 * @param[in] stream the file stream to parse
 *
 * @return integer type that is used to mask failure during read operation
 *
 * @remark  The original code is public domain -- Will Hartung 4/9/09
 *          Modifications, public domain as well, by Antti Haapala, 11/10/17
 *          Switched to getc on 5/23/19
 *          https://stackoverflow.com/questions/735126/are-there-alternate-implementations-of-gnu-getline-interface/
 */
ssize_t dataset::getline(char** lineptr, size_t* n, FILE* stream)
{
    size_t read;
    int character;

    if (lineptr == NULL || stream == NULL || n == NULL)
    {
        errno = EINVAL;
        return -1;
    }

    character = getc(stream);

    if (character == EOF)
    {
        return -1;
    }

    if (*lineptr == NULL)
    {
        *lineptr = (char*)malloc(128);

        if (*lineptr == NULL)
        {
            return -1;
        }

        *n = 128;
    }

    read = 0;

    while (character != EOF)
    {
        if (read + 1 >= *n)
        {
            size_t new_size = *n + (*n >> 2);

            if (new_size < 128)
            {
                new_size = 128;
            }

            char* new_ptr = (char*)realloc(*lineptr, new_size);

            if (new_ptr == NULL)
            {
                return -1;
            }
            *n = new_size;
            *lineptr = new_ptr;
        }

        ((unsigned char*)(*lineptr))[read++] = character;

        if (character == '\n')
        {
            break;
        }

        character = getc(stream);
    }

    (*lineptr)[read] = '\0';
    return read;
}

/**
 * Parses a CSV file and splits contents into input and output, to train a neural network.
 *
 * @param[in] filename the file path of the CSV file to parse
 * @param[in] dataset_flag  if `0`, then the function parses training data
 *                          if `1`, then the function parses evaluation data
 * @param[in] x_max this is used to normalize the dataset in range [0, 1]
 *
 * @note The structure of the csv must obey the following rules:
 *          * The first row contains the column descriptions
 *          * All other cells contain integers
 *          * The first column is the expected output
 *          * All other columns operate as input for the neural network
 *
 * @note    The `dataset_flag` is nothing more than an indicator for the UI. In
 *          other words it only tells the function which message to display, the
 *          message about parsing either the training or the evaluation data subset.
 */

void dataset::read_csv(const char* filename, int dataset_flag, double x_max)
{
    FILE* stream;
    stream = fopen(filename, "r");

    int read = 0, columns = 0, rows = 1, intval, y_idx;
    char* line = NULL, delimiter[] = ",";
    std::string training_message = "Loading training dataset";
    std::string evalation_message = "Loading evaluation dataset";
    size_t len = 0;


    if (!stream)                                                                                                /// Mask failure in opening the given file
    {
        printf("The file %s was not opened\n", filename);
        exit(2);                                                                                                /// [CSC746] stop instead of continuing with no data
    }
    else
    {
        if (!g_quiet) std::cout << "\n";

        progress_bar progress{ dataset_flag == 0 ? training_message : evalation_message, '*', CLI_WINDOW_WIDTH };

        rewind(stream);

        X = new double* [samples];                                                                              /// Initializes the X instance, which is the container with the neural network's input samples
        Y = new double* [samples];                                                                              /// Initializes the Y instance, which is the container with the neural network's corresponding (expected) outputs

        if ((read = getline(&line, &len, stream)) != -1)                                                        /// Parse first row in the given CSV file
        {
            char* token = strtok(line, delimiter);                                                              /// Split row in tokens based on the file separator, which in this case is the comma character

            while (token != NULL)
            {
                token = strtok(NULL, delimiter);
                columns += 1;                                                                                   /// Count number of columns
            }
        }

        dimensions = columns - 1;

        while ((read = getline(&line, &len, stream)) != -1)                                                     /// Do the same for all the other rows
        {

            if (!g_quiet && (rows % 1000 == 0 || rows == samples))                                              /// [CSC746] update the bar every 1000 rows, and not at all with --quiet
                progress.indicate_progress((rows + 0.0) / samples);                                                 /// Use a progress bar as user interface since the dataset might be large

            char* token = strtok(line, delimiter);

            columns = 0;

            X[rows - 1] = new double[dimensions];                                                               /// Initialize `X` placeholder. In this container, we will store the samples' input for the model
            Y[rows - 1] = new double[classes];                                                                  /// Initialize `Y` placeholder. In this container, we will store the samples' corresponding (expected) to train the model

            if (sscanf(token, "%d", &intval) != 1)                                                              /// Masks invalid data error
            {
                fprintf(stderr, "error - not an integer");                                                      /// Expecting integer value type data
            }

            for (y_idx = 0; y_idx < classes; y_idx += 1)                                                        /// Convert integer to `Y` value for the model depending on the number of classes
            {
                if (y_idx == intval)
                {
                    Y[rows - 1][y_idx] = 1.0;
                }
                else
                {
                    Y[rows - 1][y_idx] = 0.0;
                }
            }

            while (token != NULL)                                                                               /// Separate fetched line into input tokens using commas as separators
            {
                token = strtok(NULL, delimiter);
                if (token != NULL)
                {
                    if (sscanf(token, "%d", &intval) != 1)                                                      /// Mask string to number casting fault
                    {
                        fprintf(stderr, "error - not an integer");
                    }

                    X[rows - 1][columns] = (intval + 0.0) / x_max;                                              /// Normalize data to avoid overflow. For the MNIST dataset, max cell value is 255
                    columns += 1;
                }
            }
            rows += 1;
        }
        fclose(stream);

        samples = rows - 1;
    }
}

/**
 * Fetches the class label. The `Y` placeholder an element initialized 
 * with 1.0 (one) indicating the sample's class. All other elements are
 * initialized with 0 (zero).
 * 
 * @param[in] sample the index of the sample in the dataset
 * 
 * @return an integer corresponding to the class of the given sample
 * 
 * @note    To solve double precision floating number comparison fault 
 *          due to precision representation error, we use the greater
 *          operand, since 0.0 < 0.9 and 1.0 > 0.9.
 */
int dataset::get_label(int sample)
{
    int label = 0;                                      /// [CSC746] initialized

    for (int i = 0; i < classes; i += 1)
    {
        if (Y[sample][i] > 0.9)
        {
            label = i;
        }
    }

    return label;
}

/**
 * Prints every sample in the dataset.
 */
void dataset::print_dataset(void)
{
    for (int i = 0; i < samples; i += 1)
    {
        std::cout << "Sample " << i << " :";
        for (int j = 0; j < dimensions; j += 1)
        {
            std::cout << X[i][j] << " ";
            if (j % CLI_WINDOW_WIDTH == 0 && j != 0)                                                            /// If the number of elements in `X` placeholder is large, split the elements into multiple lines
            {
                std::cout << "\n";
            }
        }
        std::cout << "\tLabel: " << get_label(i);
        std::cout << std::endl;
    }
}

/**
 * [CSC746] Fills `labels` from the one-hot `Y` rows.
 */
void dataset::fill_labels(void)
{
    delete[] labels;
    labels = new int[samples];
    for (int i = 0; i < samples; i += 1)
    {
        labels[i] = get_label(i);
    }
}

/**
 * [CSC746] Keeps only the first n samples and frees the rest.
 */
void dataset::truncate(int n)
{
    if (n <= 0 || n >= samples) return;
    for (int i = n; i < samples; i += 1)
    {
        delete[] X[i];
        delete[] Y[i];
    }
    samples = n;
    fill_labels();
}

namespace
{
    const char CACHE_MAGIC[8] = { 'N','N','7','4','6','v','1','\0' };
}

/**
 * [CSC746] Writes the dataset as raw bytes: header, then one label byte and
 * `dimensions` pixel bytes per sample. Written to a temporary file and renamed,
 * so two jobs starting at the same time cannot leave a half-written cache.
 */
void dataset::write_cache(const std::string& path, double x_max) const
{
    std::string tmp = path + ".tmp." + std::to_string((long)getpid());
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;                                                     /// No write permission: just skip the cache
    int32_t header[3] = { samples, dimensions, classes };
    fwrite(CACHE_MAGIC, 1, sizeof(CACHE_MAGIC), f);
    fwrite(header, sizeof(int32_t), 3, f);
    std::vector<unsigned char> buf(dimensions + 1);
    for (int i = 0; i < samples; i += 1)
    {
        buf[0] = (unsigned char)labels[i];
        for (int j = 0; j < dimensions; j += 1)
        {
            buf[j + 1] = (unsigned char)std::lround(X[i][j] * x_max);
        }
        fwrite(buf.data(), 1, buf.size(), f);
    }
    fclose(f);
    rename(tmp.c_str(), path.c_str());
}

/**
 * [CSC746] Reads a cache written by write_cache. Returns false if it is missing or invalid.
 */
bool dataset::read_cache(const std::string& path, double x_max)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    int32_t header[3];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, CACHE_MAGIC, 8) != 0 ||
        fread(header, sizeof(int32_t), 3, f) != 3 || header[0] <= 0 || header[2] != classes ||
        header[0] > samples)
    {
        fclose(f);
        return false;
    }
    samples = header[0];
    dimensions = header[1];
    X = new double* [samples];
    Y = new double* [samples];
    std::vector<unsigned char> buf(dimensions + 1);
    for (int i = 0; i < samples; i += 1)
    {
        if (fread(buf.data(), 1, buf.size(), f) != buf.size())
        {
            fclose(f);
            throw std::runtime_error("truncated cache file " + path + " (delete it and rerun)");
        }
        X[i] = new double[dimensions];
        Y[i] = new double[classes];
        for (int c = 0; c < classes; c += 1)
        {
            Y[i][c] = (c == buf[0]) ? 1.0 : 0.0;
        }
        for (int j = 0; j < dimensions; j += 1)
        {
            X[i][j] = (buf[j + 1] + 0.0) / x_max;                           /// Same expression as read_csv, so values are identical
        }
    }
    fclose(f);
    fill_labels();
    return true;
}

/**
 * [CSC746] Loads `csv_path`, preferring `csv_path + ".cache"` when it is newer than the CSV.
 */
void dataset::load(const std::string& csv_path, int dataset_flag, double x_max)
{
    std::string cache = csv_path + ".cache";
    struct stat cs, ds;
    bool cache_fresh = stat(cache.c_str(), &cs) == 0 && stat(csv_path.c_str(), &ds) == 0 && cs.st_mtime >= ds.st_mtime;
    if (cache_fresh && read_cache(cache, x_max))
    {
        return;
    }
    read_csv(csv_path.c_str(), dataset_flag, x_max);
    if (!g_quiet) std::cout << "\n";
    fill_labels();
    write_cache(cache, x_max);
}
