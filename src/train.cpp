/**
 * train.cpp  [CSC746, new file]
 *
 * Training driver shared by all modes: allocates per-thread state, shuffles
 * the data each epoch, times each training segment, evaluates test accuracy,
 * and prints / writes one CSV row per evaluation point.
 *
 * Only the training calls are timed (interval_time). Shuffling, evaluation and
 * output are outside the timed region.
 */

#include "train.hpp"
#include "counters.hpp"
#include <numeric>
#include <unistd.h>
#include <sys/stat.h>

const char* mode_name(Mode m)
{
    switch (m)
    {
    case Mode::serial: return "serial";
    case Mode::original: return "original";
    case Mode::locked: return "locked";
    case Mode::reduction: return "reduction";
    case Mode::hogwild: return "hogwild";
    }
    return "?";
}

bool parse_mode(const std::string& s, Mode& m)
{
    for (Mode x : { Mode::serial, Mode::original, Mode::locked, Mode::reduction, Mode::hogwild })
    {
        if (s == mode_name(x))
        {
            m = x;
            return true;
        }
    }
    return false;
}

namespace
{
    std::string env_or(const char* name, const char* fallback)
    {
        const char* v = getenv(name);
        return (v != nullptr && v[0] != '\0') ? v : fallback;
    }

    std::string sanitize(const std::string& s)
    {
        std::string r;
        for (char c : s) r += (isalnum((unsigned char)c) ? (char)tolower((unsigned char)c) : '_');
        return r;
    }

    bool file_is_empty(const std::string& path)
    {
        struct stat st;
        return stat(path.c_str(), &st) != 0 || st.st_size == 0;
    }
}

int run_training(nn& net, dataset& train, dataset& test, const Config& cfg)
{
    const int p = cfg.threads;
    const long N = train.samples;
    const double flops = flops_per_example(net);
    const std::vector<std::string>& ctr_names = counters_names();

    // Per-thread state, allocated and first-touched by the thread that owns it.
    std::vector<ThreadState*> ts(p, nullptr);
#pragma omp parallel num_threads(p)
    {
        const int tid = omp_get_thread_num();
        ThreadState* t = new ThreadState();
        t->ws.allocate(net.layers);
        t->ctr.assign(ctr_names.size(), 0LL);
        if (cfg.mode == Mode::reduction)
        {
            const size_t bytes = ((net.n_weights * sizeof(double) + CACHE_LINE - 1) / CACHE_LINE) * CACHE_LINE;
            t->grad = (double*)aligned_alloc(CACHE_LINE, bytes);
            std::memset(t->grad, 0, bytes);
        }
        ts[tid] = t;
    }

    // Data order: one fixed-seed shuffle per epoch, identical for every mode and thread count.
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(cfg.seed + 1);

    // CSV output
    std::ofstream csv;
    if (!cfg.out_csv.empty())
    {
        const bool header = file_is_empty(cfg.out_csv);
        csv.open(cfg.out_csv, std::ios::app);
        if (!csv)
        {
            std::cerr << "cannot open " << cfg.out_csv << " for writing\n";
            return 1;
        }
        if (header)
        {
            csv << "tag,mode,threads,batch,lr,seed,rep,n_train,n_test,bind,places,hostname,"
                   "epoch,progress,interval_time,cum_time,examples,train_loss,train_acc,test_acc,eval_time,"
                   "flops_per_example,mflops,lock_wait,lock_hold,reduce_time,t_fwd,t_bwd";
            for (const std::string& n : ctr_names) csv << ",ctr_" << sanitize(n);
            csv << "\n";
        }
    }
    char host[256] = "unknown";
    gethostname(host, sizeof(host) - 1);
    const std::string bind = env_or("OMP_PROC_BIND", "unset");
    const std::string places = env_or("OMP_PLACES", "unset");
    const int batch_col = (cfg.mode == Mode::reduction) ? cfg.batch : 1;

    // Segment length: the epoch is split into evals_per_epoch pieces
    // (for reduction, on mini-batch boundaries).
    const int S = std::max(1, cfg.evals_per_epoch);
    long seg = (N + S - 1) / S;
    if (cfg.mode == Mode::reduction)
    {
        seg = ((seg + cfg.batch - 1) / cfg.batch) * cfg.batch;
    }

    double cum = 0.0;
    double time_to_target = -1.0, progress_at_target = -1.0, last_acc = -1.0;
    bool stop = false;

    for (int epoch = 1; epoch <= cfg.epochs && !stop; epoch += 1)
    {
        std::shuffle(order.begin(), order.end(), rng);
        for (long b = 0; b < N && !stop; b += seg)
        {
            const long e = std::min(N, b + seg);
            for (ThreadState* t : ts) t->reset_interval();

            const double t0 = omp_get_wtime();
            switch (cfg.mode)
            {
            case Mode::serial:    train_serial(net, train, order.data(), b, e, cfg, ts); break;
            case Mode::original:  train_original(net, train, order.data(), b, e, cfg, ts); break;
            case Mode::locked:    train_locked(net, train, order.data(), b, e, cfg, ts); break;
            case Mode::reduction: train_reduction(net, train, order.data(), b, e, cfg, ts); break;
            case Mode::hogwild:   train_hogwild(net, train, order.data(), b, e, cfg, ts); break;
            }
            const double dt = omp_get_wtime() - t0;
            cum += dt;

            // Sum the per-thread values.
            double loss = 0.0, lock_wait = 0.0, lock_hold = 0.0, t_fwd = 0.0, t_bwd = 0.0, reduce = 0.0;
            long correct = 0, examples = 0;
            std::vector<long long> ctr(ctr_names.size(), 0LL);
            for (ThreadState* t : ts)
            {
                loss += t->loss;
                correct += t->correct;
                examples += t->examples;
                lock_wait += t->lock_wait;
                lock_hold += t->lock_hold;
                t_fwd += t->t_fwd;
                t_bwd += t->t_bwd;
                reduce += t->reduce;
                for (size_t c = 0; c < ctr.size() && c < t->ctr.size(); c += 1) ctr[c] += t->ctr[c];
            }

            double acc = std::numeric_limits<double>::quiet_NaN(), eval_time = 0.0;
            if (cfg.eval)
            {
                const double e0 = omp_get_wtime();
                acc = evaluate_accuracy(net, test, ts, p);
                eval_time = omp_get_wtime() - e0;
                last_acc = acc;
            }
            const double progress = (epoch - 1) + (double)e / N;
            const double mflops = flops * examples / dt / 1e6;
            if (cfg.eval && time_to_target < 0.0 && acc >= cfg.target)
            {
                time_to_target = cum;
                progress_at_target = progress;
                if (cfg.stop_at_target) stop = true;
            }

            if (!g_quiet)
            {
                std::cout << std::fixed << std::setprecision(2)
                          << "epoch " << std::setw(5) << progress
                          << " | train " << std::setprecision(3) << std::setw(7) << dt << " s"
                          << " (cum " << std::setw(7) << cum << " s)"
                          << " | " << std::setprecision(0) << std::setw(6) << mflops << " MFLOP/s"
                          << " | loss " << std::setprecision(4) << loss / std::max(1L, examples)
                          << " | train acc " << (double)correct / std::max(1L, examples);
                if (cfg.eval) std::cout << " | test acc " << acc;
                if (cfg.mode == Mode::locked) std::cout << " | lock wait " << std::setprecision(1) << 100.0 * lock_wait / (p * dt) << "%";
                if (cfg.mode == Mode::reduction) std::cout << " | reduce " << std::setprecision(1) << 100.0 * reduce / dt << "%";
                if (cfg.mode == Mode::serial) std::cout << " | update share f " << std::setprecision(3) << lock_hold / dt;
                std::cout << std::endl;
            }

            if (csv)
            {
                csv << std::setprecision(10) << std::defaultfloat
                    << cfg.tag << "," << mode_name(cfg.mode) << "," << p << "," << batch_col << "," << cfg.lr << ","
                    << cfg.seed << "," << cfg.rep << "," << N << "," << test.samples << ","
                    << bind << "," << places << "," << host << ","
                    << epoch << "," << progress << "," << dt << "," << cum << "," << examples << ","
                    << loss / std::max(1L, examples) << "," << (double)correct / std::max(1L, examples) << ",";
                if (cfg.eval) csv << acc;
                csv << "," << eval_time << "," << flops << "," << mflops << ","
                    << lock_wait << "," << lock_hold << "," << reduce << "," << t_fwd << "," << t_bwd;
                for (long long v : ctr) csv << "," << v;
                csv << "\n";
                csv.flush();
            }
        }
    }

    // One summary line that is easy to grep from the job logs.
    double sum_sq = 0.0;
    const double sum = net.checksum(&sum_sq);
    std::cout << std::setprecision(6) << std::defaultfloat
              << "RESULT mode=" << mode_name(cfg.mode) << " threads=" << p << " batch=" << batch_col
              << " lr=" << cfg.lr << " train_time=" << cum << " final_test_acc=" << last_acc
              << " time_to_target=" << time_to_target << " epochs_to_target=" << progress_at_target
              << std::endl;
    std::cout << std::setprecision(17) << "CHECKSUM sum=" << sum << " sumsq=" << sum_sq << std::endl;

    for (ThreadState* t : ts) delete t;
    return 0;
}
