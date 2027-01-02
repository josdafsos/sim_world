/* Keep the shared RNG in order. A successful trial may consume more draws
   inside the callback before it is safe to sample the next neighbor. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <numpy/random/bitgen.h>

/* The bound callable owns both the NumPy generator and its public capsule.
   One isolated world owns the stream. All calls run with the GIL held. */
static bitgen_t *
get_stream(PyObject *owner)
{
    return PyCapsule_GetPointer(PyTuple_GET_ITEM(owner, 1), "BitGenerator");
}

static PyObject *
stream_random(PyObject *owner, PyObject *unused)
{
    bitgen_t *stream = get_stream(owner);
    if (stream == NULL) {
        return NULL;
    }
    return PyFloat_FromDouble(stream->next_double(stream->state));
}

static PyObject *
bind_random(PyObject *module, PyObject *generator)
{
    static PyMethodDef method = {"random", stream_random, METH_NOARGS, NULL};
    PyObject *capsule = PyObject_GetAttrString(generator, "capsule");
    if (capsule == NULL) {
        return NULL;
    }
    if (!PyCapsule_IsValid(capsule, "BitGenerator")) {
        Py_DECREF(capsule);
        PyErr_SetString(PyExc_TypeError, "expected a NumPy bit generator");
        return NULL;
    }
    PyObject *owner = PyTuple_Pack(2, generator, capsule);
    Py_DECREF(capsule);
    if (owner == NULL) {
        return NULL;
    }
    PyObject *method_obj = PyCFunction_New(&method, owner);
    Py_DECREF(owner);
    return method_obj;
}

/* Only bypass Python for our own callable. Instrumented draws, custom RNGs
   and module-level random.random must still see every call. */
static bitgen_t *
bound_stream(PyObject *draw)
{
    if (PyCFunction_Check(draw) && PyCFunction_GET_FUNCTION(draw) == stream_random) {
        return get_stream(PyCFunction_GET_SELF(draw));
    }
    return NULL;
}

/* Planting and population loss use randint(1, limit). Match Python's
   getrandbits(limit.bit_length()) rejection loop, even at powers of two. */
static int
draw_population(bitgen_t *stream, int limit)
{
    int shift = 32;
    for (int n = limit; n; n >>= 1) {
        --shift;
    }
    uint32_t value;
    do {
        value = stream->next_uint32(stream->state) >> shift;
    } while (value >= (uint32_t)limit);
    return (int)value + 1;
}

static PyObject *
stream_action(PyObject *owner, PyObject *size)
{
    long limit = PyLong_AsLong(size);
    if (limit == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (limit < 1 || limit > INT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "invalid action space");
        return NULL;
    }
    bitgen_t *stream = get_stream(owner);
    if (stream == NULL) {
        return NULL;
    }
    return PyLong_FromLong(draw_population(stream, (int)limit) - 1);
}

static PyObject *
bind_action(PyObject *module, PyObject *draw)
{
    static PyMethodDef method = {"draw_action", stream_action, METH_O, NULL};
    if (bound_stream(draw) == NULL) {
        PyErr_SetString(PyExc_TypeError, "expected a native world draw");
        return NULL;
    }
    /* Share the owning tuple, so the generator outlives either callable. */
    return PyCFunction_New(&method, PyCFunction_GET_SELF(draw));
}

static PyObject *
population_draw(PyObject *module, PyObject *args)
{
    PyObject *capsule;
    int limit;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &limit)) {
        return NULL;
    }
    bitgen_t *stream = PyCapsule_GetPointer(capsule, "BitGenerator");
    if (stream == NULL) {
        return NULL;
    }
    if (limit < 1) {
        PyErr_SetString(PyExc_ValueError, "expected a positive population limit");
        return NULL;
    }
    return PyLong_FromLong(draw_population(stream, limit));
}

static int
sample_double(PyObject *draw, double *value)
{
    PyObject *sample = PyObject_CallNoArgs(draw);
    if (sample == NULL) {
        return -1;
    }
    *value = PyFloat_CheckExact(sample) ? PyFloat_AS_DOUBLE(sample)
                                       : PyFloat_AsDouble(sample);
    Py_DECREF(sample);
    return *value == -1.0 && PyErr_Occurred() ? -1 : 0;
}

static int
hit(PyObject *draw, double probability)
{
    double value;
    if (sample_double(draw, &value) < 0) {
        return -1;
    }
    return value < probability;
}

/* Fill only the known prefix. The next operation can be randint or a
   callback, so drawing to the end of the scratch buffer would change replay. */
static PyObject *
fill_draws(PyObject *module, PyObject *args)
{
    PyObject *draw, *output;
    Py_buffer buffer;
    Py_ssize_t start, count;
    if (!PyArg_ParseTuple(args, "OOnn", &draw, &output, &start, &count) ||
        PyObject_GetBuffer(output, &buffer, PyBUF_WRITABLE | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
        return NULL;
    }
    Py_ssize_t capacity = buffer.len / sizeof(double);
    bitgen_t *stream = bound_stream(draw);
    if (strcmp(buffer.format, "d") != 0 || start < 0 || count < 0 ||
        start > capacity || count > capacity - start) {
        PyErr_SetString(PyExc_ValueError, "invalid draw buffer range");
    } else {
        for (Py_ssize_t i = start; i < start + count; ++i) {
            double value;
            if (stream != NULL) {
                value = stream->next_double(stream->state);
            } else if (sample_double(draw, &value) < 0) {
                break;
            }
            memcpy((char *)buffer.buf + i * sizeof(double), &value, sizeof(value));
        }
    }
    PyBuffer_Release(&buffer);
    if (PyErr_Occurred()) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static int
trials(PyObject *draw, double probability, PyObject *tiles, PyObject *land)
{
    Py_ssize_t count = PyTuple_GET_SIZE(tiles);
    for (Py_ssize_t i = 0; i < count; ++i) {
        int success = hit(draw, probability);
        if (success < 0) {
            return -1;
        }
        if (success) {
            PyObject *result = PyObject_CallOneArg(land, PyTuple_GET_ITEM(tiles, i));
            if (result == NULL) {
                return -1;
            }
            Py_DECREF(result);
        }
    }
    return 0;
}

static PyObject *
scatter(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 4 || !PyTuple_Check(args[2])) {
        PyErr_SetString(PyExc_TypeError,
                        "expected draw, probability, tuple of tiles and callback");
        return NULL;
    }
    double probability = PyFloat_AsDouble(args[1]);
    if (PyErr_Occurred() || trials(args[0], probability, args[2], args[3]) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static int
spread_one(PyObject *draw, PyObject *params)
{
    double coefficient, size, count, limit;
    PyObject *tiles, *land, *evolve;
    if (!PyArg_ParseTuple(params, "ddddO!OO", &coefficient, &size, &count, &limit,
                          &PyTuple_Type, &tiles, &land, &evolve)) {
        return -1;
    }
    double denominator = limit * PyTuple_GET_SIZE(tiles);
    if (denominator == 0.0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "empty seed neighborhood or zero plant limit");
        return -1;
    }
    double probability = coefficient * (size * count) / denominator;
    if (trials(draw, probability, tiles, land) < 0) {
        return -1;
    }
    PyObject *result = PyObject_CallNoArgs(evolve);
    if (result == NULL) {
        return -1;
    }
    Py_DECREF(result);
    return 0;
}

static PyObject *
scatter_many(PyObject *module, PyObject *args)
{
    PyObject *sources, *draw, *prepare;
    if (!PyArg_ParseTuple(args, "OOO", &sources, &draw, &prepare)) {
        return NULL;
    }
    PyObject *iterator = PyObject_GetIter(sources);
    if (iterator == NULL) {
        return NULL;
    }
    PyObject *source;
    while ((source = PyIter_Next(iterator))) {
        /* Earlier callbacks may change this source's count or its neighbors. */
        PyObject *params = PyObject_CallOneArg(prepare, source);
        Py_DECREF(source);
        if (params == NULL) {
            break;
        }
        int status = params == Py_None ? 0 : spread_one(draw, params);
        Py_DECREF(params);
        if (status < 0) {
            break;
        }
    }
    Py_DECREF(iterator);
    if (PyErr_Occurred()) {
        return NULL;
    }
    Py_RETURN_NONE;
}

/* Compact slots are frozen after growth. Read count, size and soil only as
   each slot is reached. Landings can change a later source's population. */
static PyObject *
scatter_grid(PyObject *module, PyObject *args)
{
    PyObject *sources, *draw, *index_of, *grass, *land, *evolve;
    Py_buffer sizes, counts, moisture, indices = {0}, kind = {0}, sand = {0};
    Py_buffer neighbors = {0}, depths = {0};
    double evolution = 0, min_size = 0;
    int empty_kind = 0;
    PyObject *install = NULL;
    Py_ssize_t width;
    double grass_coeff, grass_limit, cactus_coeff, cactus_limit, dry;
    if (!PyArg_ParseTuple(args, "OOOOOO(n(dd)(dd)d)y*y*y*|y*y*(y*y*d)(Oid)", &sources, &draw,
                          &index_of, &grass, &land, &evolve, &width,
                          &grass_coeff, &grass_limit, &cactus_coeff, &cactus_limit,
                          &dry, &sizes, &counts, &moisture, &kind, &sand,
                          &neighbors, &depths, &evolution, &install, &empty_kind, &min_size)) {
        return NULL;
    }
    PyObject *it = NULL, *source = NULL;
    bitgen_t *stream = bound_stream(draw);
    Py_ssize_t length = sizes.len / sizeof(double);
    Py_ssize_t pos = 0, slots = 0;
    long grass_kind = 0;
    if (width <= 0 || grass_limit <= 0 || cactus_limit <= 0 ||
        moisture.len != sizes.len || counts.len != length * sizeof(int32_t)) {
        PyErr_SetString(PyExc_ValueError, "invalid vegetation buffers or seed limits");
        goto done;
    }
    if (kind.obj != NULL) {
        /* In indexed mode the third argument is the slot-to-plant list. */
        if (!PyList_Check(index_of) || PyList_GET_SIZE(index_of) != length ||
            sand.obj == NULL || kind.len != length || sand.len != length) {
            PyErr_SetString(PyExc_ValueError, "inconsistent seed grid");
            goto done;
        }
        grass_kind = PyLong_AsLong(grass);
        if (PyErr_Occurred() || PyObject_GetBuffer(sources, &indices, PyBUF_SIMPLE) < 0) {
            goto done;
        }
        if (indices.len % sizeof(Py_ssize_t) != 0) {
            PyErr_SetString(PyExc_ValueError, "expected contiguous intp indices");
            goto done;
        }
        slots = indices.len / sizeof(Py_ssize_t);
    } else {
        /* Explicit lists supplied by callers preserve their original objects. */
        it = PyObject_GetIter(sources);
        if (it == NULL) {
            goto done;
        }
    }
    if (neighbors.obj != NULL &&
        (stream == NULL || kind.obj == NULL || counts.readonly || width != 25 ||
         (install != NULL && (sizes.readonly || !PyCallable_Check(install))) ||
         neighbors.len % (25 * sizeof(int32_t)) != 0 ||
         neighbors.len / (25 * sizeof(int32_t)) != length ||
         depths.len != sizes.len || sizes.len % sizeof(double) != 0 ||
         !(grass_limit >= 1 && grass_limit <= INT32_MAX && grass_limit == (int)grass_limit))) {
        PyErr_SetString(PyExc_ValueError, "invalid native landing buffers or stream");
        goto done;
    }
    for (;;) {
        Py_ssize_t i;
        if (it != NULL) {
            source = PyIter_Next(it);
            if (source == NULL) {
                break;
            }
            PyObject *slot = PyObject_CallOneArg(index_of, source);
            if (slot == NULL) {
                goto done;
            }
            i = PyLong_AsSsize_t(slot);
            Py_DECREF(slot);
        } else {
            if (pos == slots) {
                break;
            }
            memcpy(&i, (char *)indices.buf + pos * sizeof(i), sizeof(i));
            ++pos;
        }
        if (i < 0 || i >= length) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_IndexError, "plant slot outside grid");
            }
            goto done;
        }
        double size, water;
        int32_t count;
        memcpy(&size, (char *)sizes.buf + i * sizeof(size), sizeof(size));
        memcpy(&count, (char *)counts.buf + i * sizeof(count), sizeof(count));
        memcpy(&water, (char *)moisture.buf + i * sizeof(water), sizeof(water));
        int is_grass = it != NULL ? (PyObject *)Py_TYPE(source) == grass
                                  : ((uint8_t *)kind.buf)[i] == grass_kind;
        double coeff = is_grass ? grass_coeff : cactus_coeff;
        double limit = is_grass ? grass_limit : cactus_limit;
        double probability = coeff * (size * count) / (limit * width);
        for (Py_ssize_t j = 0; j < width; ++j) {
            int success = stream != NULL ? stream->next_double(stream->state) < probability
                                         : hit(draw, probability);
            if (success < 0) {
                goto done;
            }
            if (success) {
                int32_t new_grass = -1;
                if (neighbors.obj != NULL && is_grass) {
                    int32_t target;
                    double depth, target_size;
                    memcpy(&target, (char *)neighbors.buf + (i * width + j) * sizeof(target), sizeof(target));
                    if (target < 0 || target >= length) {
                        PyErr_SetString(PyExc_IndexError, "seed destination outside grid");
                        goto done;
                    }
                    memcpy(&depth, (char *)depths.buf + target * sizeof(depth), sizeof(depth));
                    if (!(depth < 1e-5)) {
                        continue;
                    }
                    if (install != NULL && ((uint8_t *)kind.buf)[target] == empty_kind) {
                        new_grass = target;
                    }
                    memcpy(&target_size, (char *)sizes.buf + target * sizeof(target_size), sizeof(target_size));
                    if (((uint8_t *)kind.buf)[target] == grass_kind && target_size >= 0) {
                        /* Even a full slot consumes randint. Later sources read the new count. */
                        int32_t population;
                        char *slot = (char *)counts.buf + target * sizeof(population);
                        memcpy(&population, slot, sizeof(population));
                        int64_t total = (int64_t)population + 1 + draw_population(stream, (int)grass_limit);
                        population = total > grass_limit ? (int32_t)grass_limit : (int32_t)total;
                        memcpy(slot, &population, sizeof(population));
                        continue;
                    }
                }
                if (source == NULL) {
                    source = PySequence_GetItem(index_of, i);
                    if (source == NULL) {
                        goto done;
                    }
                }
                PyObject *offset = PyLong_FromSsize_t(j);
                if (offset == NULL) {
                    goto done;
                }
                PyObject *result = PyObject_CallFunctionObjArgs(
                    new_grass >= 0 ? install : land, source, offset, NULL);
                Py_DECREF(offset);
                if (result == NULL) {
                    goto done;
                }
                Py_DECREF(result);
                if (new_grass >= 0) {
                    /* Publish the Python handle before drawing, exactly as plant()
                       does. A later landing must see this population immediately. */
                    double initial = min_size + stream->next_double(stream->state) * 0.5;
                    int32_t n = draw_population(stream, (int)grass_limit);
                    if (n < (int)grass_limit) {
                        ++n;
                    }
                    memcpy((char *)sizes.buf + new_grass * sizeof(initial), &initial, sizeof(initial));
                    memcpy((char *)counts.buf + new_grass * sizeof(n), &n, sizeof(n));
                }
            }
        }
        if (is_grass && water < dry && (it != NULL || ((uint8_t *)sand.buf)[i]) &&
            (neighbors.obj == NULL || stream->next_double(stream->state) < evolution)) {
            if (source == NULL) {
                source = PySequence_GetItem(index_of, i);
                if (source == NULL) {
                    goto done;
                }
            }
            PyObject *result = PyObject_CallOneArg(evolve, source);
            if (result == NULL) {
                goto done;
            }
            Py_DECREF(result);
        }
        Py_CLEAR(source);
    }
done:
    Py_XDECREF(source);
    Py_XDECREF(it);
    PyBuffer_Release(&indices);
    PyBuffer_Release(&kind);
    PyBuffer_Release(&sand);
    PyBuffer_Release(&neighbors);
    PyBuffer_Release(&depths);
    PyBuffer_Release(&sizes);
    PyBuffer_Release(&counts);
    PyBuffer_Release(&moisture);
    if (PyErr_Occurred()) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"bind_action", bind_action, METH_O, "Bind zero-based action draws to a world stream."},
    {"scatter_install", scatter_grid, METH_VARARGS, "Initialize new grass in the native trial stream."},
    {"scatter_cached", scatter_grid, METH_VARARGS, "Use wrapped destinations for built-in grass landings."},
    {"scatter_indices", scatter_grid, METH_VARARGS, "Spread seeds from frozen numeric slots."},
    {"population_draw", population_draw, METH_VARARGS, "Draw an integer from 1 through limit."},
    {"bind_random", bind_random, METH_O, "Bind a world's NumPy bit generator to a scalar draw."},
    {"fill_draws", fill_draws, METH_VARARGS, "Fill a range of a writable float64 buffer."},
    {"scatter_grid", scatter_grid, METH_VARARGS,
     "Sample built-in plants from contiguous float64, int32 and float64 fields."},
    {"scatter_many", scatter_many, METH_VARARGS,
     "Process a day's seed sources in order, including evolution."},
    {"scatter", (PyCFunction)scatter, METH_FASTCALL,
     "Sample one trial per neighbor and visit successful targets in order."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_seed_trials", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__seed_trials(void)
{
    return PyModule_Create(&module);
}
