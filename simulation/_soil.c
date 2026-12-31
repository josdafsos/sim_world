/* Batch the numerical part of erosion while keeping each tile's live,
   insertion-ordered content dictionary available to Python. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>

typedef struct {
    PyObject *key;
    double fraction;
} Part;

static int
mix(PyObject *tile, PyObject *soil, PyObject *material, double delta,
    PyObject *properties, PyObject *publish)
{
    /* Hold the keys across deletion. The added material goes last if new. */
    PyObject *keys = PyDict_Keys(soil);
    if (!keys) return -1;
    int status = -1;
    Py_ssize_t n = PyList_GET_SIZE(keys), added = -1;
    Part local[4];
    Part *parts = n < 4 ? local : PyMem_New(Part, n + 1);
    if (!parts) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *key = PyList_GET_ITEM(keys, i);
        PyObject *value = PyObject_GetItem(soil, key);
        if (!value) goto done;
        parts[i].key = key;
        parts[i].fraction = PyFloat_AsDouble(value);
        Py_DECREF(value);
        if (PyErr_Occurred()) goto done;
        int equal = PyObject_RichCompareBool(key, material, Py_EQ);
        if (equal < 0) goto done;
        if (equal) added = i;
    }
    if (added < 0) {
        added = n++;
        parts[added].key = material;
        parts[added].fraction = 0;
    }
    parts[added].fraction += fabs(delta);
    double reduction = fabs(delta) / n, total = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i != added) {
            parts[i].fraction -= reduction;
            if (parts[i].fraction < 1e-6) {
                if (PyDict_DelItem(soil, parts[i].key) < 0) goto done;
                parts[i].key = NULL;
                continue;
            }
        }
        total += parts[i].fraction;
    }
    if (total == 0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "empty soil mixture");
        goto done;
    }
    double nutrition = 0, absorption = 0;
    Py_ssize_t best = -1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *key = parts[i].key;
        if (!key) continue;
        double fraction = (parts[i].fraction /= total);
        PyObject *value = PyFloat_FromDouble(fraction);
        if (!value) goto done;
        int written = PyDict_SetItem(soil, key, value);
        Py_DECREF(value);
        if (written < 0) goto done;
        if (best < 0 || fraction > parts[best].fraction) best = i;
        PyObject *spec = PyObject_GetItem(properties, key);
        if (!spec) goto done;
        PyObject *food = PyMapping_GetItemString(spec, "nutritional value");
        PyObject *water = food ? PyMapping_GetItemString(spec, "water absorption") : NULL;
        Py_DECREF(spec);
        if (water) {
            nutrition += fraction * PyFloat_AsDouble(food);
            if (!PyErr_Occurred()) absorption += fraction * PyFloat_AsDouble(water);
        }
        Py_XDECREF(food);
        Py_XDECREF(water);
        if (PyErr_Occurred()) goto done;
    }
    PyObject *result = PyObject_CallFunction(publish, "OdOdd", tile,
        delta * (1.0 - parts[added].fraction), parts[best].key, nutrition, absorption);
    if (result) {
        Py_DECREF(result);
        status = 0;
    }
done:
    if (parts != local) PyMem_Free(parts);
    Py_DECREF(keys);
    return status;
}

static PyObject *
erode(PyObject *module, PyObject *args)
{
    PyObject *tiles, *indices, *material, *properties, *publish;
    Py_buffer changes;
    if (!PyArg_ParseTuple(args, "O!y*O!UOO", &PyTuple_Type, &tiles, &changes,
                          &PyList_Type, &indices, &material, &properties, &publish))
        return NULL;
    int status = -1;
    Py_ssize_t length = PyTuple_GET_SIZE(tiles);
    if (changes.len != length * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "expected one float64 change per tile");
        goto done;
    }
    for (Py_ssize_t j = 0; j < PyList_GET_SIZE(indices); ++j) {
        Py_ssize_t i = PyLong_AsSsize_t(PyList_GET_ITEM(indices, j));
        if (PyErr_Occurred()) goto done;
        PyObject *tile = PyTuple_GetItem(tiles, i);
        if (!tile) goto done;
        PyObject *soil = PyObject_GetAttrString(tile, "content_dict");
        if (!soil) goto done;
        double delta;
        memcpy(&delta, (char *)changes.buf + i * sizeof(double), sizeof(double));
        int ok = mix(tile, soil, material, delta, properties, publish);
        Py_DECREF(soil);
        if (ok < 0) goto done;
    }
    status = 0;
done:
    PyBuffer_Release(&changes);
    if (status < 0) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"erode", erode, METH_VARARGS, "Apply a row-ordered batch of material changes."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_soil", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__soil(void) { return PyModule_Create(&module); }
