/* Keep the shared RNG in order. A successful trial may consume more draws
   inside the callback before it is safe to sample the next neighbor. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

static int
hit(PyObject *draw, double probability)
{
    PyObject *sample = PyObject_CallNoArgs(draw);
    if (sample == NULL) {
        return -1;
    }
    double value = PyFloat_CheckExact(sample) ? PyFloat_AS_DOUBLE(sample)
                                              : PyFloat_AsDouble(sample);
    Py_DECREF(sample);
    if (value == -1.0 && PyErr_Occurred()) {
        return -1;
    }
    return value < probability;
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

/* The source sequence is frozen before spreading. Read the numeric fields
   only when a source is reached, since landings can change later counts. */
static PyObject *
scatter_grid(PyObject *module, PyObject *args)
{
    PyObject *sources, *draw, *index_of, *grass, *land, *evolve;
    Py_buffer sizes, counts, moisture;
    Py_ssize_t width;
    double grass_coeff, grass_limit, cactus_coeff, cactus_limit, dry;
    if (!PyArg_ParseTuple(args, "OOOOOO(n(dd)(dd)d)y*y*y*", &sources, &draw,
                          &index_of, &grass, &land, &evolve, &width,
                          &grass_coeff, &grass_limit, &cactus_coeff, &cactus_limit,
                          &dry, &sizes, &counts, &moisture)) {
        return NULL;
    }
    PyObject *it = NULL;
    Py_ssize_t length = sizes.len / sizeof(double);
    if (width <= 0 || grass_limit <= 0 || cactus_limit <= 0 ||
        moisture.len != sizes.len || counts.len / sizeof(int32_t) != length) {
        PyErr_SetString(PyExc_ValueError, "invalid vegetation buffers or seed limits");
        goto done;
    }
    it = PyObject_GetIter(sources);
    if (it == NULL) {
        goto done;
    }
    PyObject *source;
    while ((source = PyIter_Next(it))) {
        PyObject *slot = PyObject_CallOneArg(index_of, source);
        if (slot == NULL) {
            Py_DECREF(source);
            goto done;
        }
        Py_ssize_t i = PyLong_AsSsize_t(slot);
        Py_DECREF(slot);
        if (i < 0 || i >= length) {
            Py_DECREF(source);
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
        int is_grass = (PyObject *)Py_TYPE(source) == grass;
        double coeff = is_grass ? grass_coeff : cactus_coeff;
        double limit = is_grass ? grass_limit : cactus_limit;
        double probability = coeff * (size * count) / (limit * width);
        for (Py_ssize_t j = 0; j < width; ++j) {
            int success = hit(draw, probability);
            if (success < 0) {
                Py_DECREF(source);
                goto done;
            }
            if (success) {
                PyObject *result = PyObject_CallFunction(land, "On", source, j);
                if (result == NULL) {
                    Py_DECREF(source);
                    goto done;
                }
                Py_DECREF(result);
            }
        }
        if (is_grass && water < dry) {
            PyObject *result = PyObject_CallOneArg(evolve, source);
            if (result == NULL) {
                Py_DECREF(source);
                goto done;
            }
            Py_DECREF(result);
        }
        Py_DECREF(source);
    }
done:
    Py_XDECREF(it);
    PyBuffer_Release(&sizes);
    PyBuffer_Release(&counts);
    PyBuffer_Release(&moisture);
    if (PyErr_Occurred()) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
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
