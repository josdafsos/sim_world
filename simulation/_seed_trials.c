/* Keep the shared RNG in order. A successful trial may consume more draws
   inside the callback before it is safe to sample the next neighbor. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *
scatter(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 4 || !PyTuple_Check(args[2])) {
        PyErr_SetString(PyExc_TypeError,
                        "expected draw, probability, tuple of tiles and callback");
        return NULL;
    }
    double probability = PyFloat_AsDouble(args[1]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    PyObject *tiles = args[2];
    Py_ssize_t count = PyTuple_GET_SIZE(tiles);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *sample = PyObject_CallNoArgs(args[0]);
        if (sample == NULL) {
            return NULL;
        }
        double value = PyFloat_CheckExact(sample) ? PyFloat_AS_DOUBLE(sample)
                                                  : PyFloat_AsDouble(sample);
        Py_DECREF(sample);
        if (value == -1.0 && PyErr_Occurred()) {
            return NULL;
        }
        if (value < probability) {
            PyObject *result = PyObject_CallOneArg(args[3], PyTuple_GET_ITEM(tiles, i));
            if (result == NULL) {
                return NULL;
            }
            Py_DECREF(result);
        }
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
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
