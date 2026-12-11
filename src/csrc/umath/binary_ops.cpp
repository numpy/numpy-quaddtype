#define PY_ARRAY_UNIQUE_SYMBOL QuadPrecType_ARRAY_API
#define PY_UFUNC_UNIQUE_SYMBOL QuadPrecType_UFUNC_API
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#define NPY_TARGET_VERSION NPY_2_4_API_VERSION
#define NO_IMPORT_ARRAY
#define NO_IMPORT_UFUNC


#include <Python.h>
#include <cstdio>

#include "numpy/arrayobject.h"
#include "numpy/ufuncobject.h"
#include "numpy/dtype_api.h"
#include "numpy/ndarraytypes.h"

#include "quad_common.h"
#include "scalar.h"
#include "dtype.h"
#include "ops.hpp"
#include "umath/promoters.hpp"
#include "umath/binary_ops.h"

static NPY_CASTING
quad_binary_op_resolve_descriptors(PyObject *self, PyArray_DTypeMeta *const dtypes[],
                                   PyArray_Descr *const given_descrs[],
                                   PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    for (int i = 0; i < 3; i++) {
        loop_descrs[i] = NULL;
    }

    QuadPrecDTypeObject *descr_in1 = (QuadPrecDTypeObject *)given_descrs[0];
    QuadPrecDTypeObject *descr_in2 = (QuadPrecDTypeObject *)given_descrs[1];
    QuadBackendType target_backend;

    // Determine target backend and if casting is needed
    NPY_CASTING casting = NPY_NO_CASTING;
    if (descr_in1->backend != descr_in2->backend) {
        target_backend = BACKEND_LONGDOUBLE;
        casting = NPY_SAFE_CASTING;
    }
    else {
        target_backend = descr_in1->backend;
    }

    // Set up input descriptors, casting if necessary
    for (int i = 0; i < 2; i++) {
        if (((QuadPrecDTypeObject *)given_descrs[i])->backend != target_backend) {
            loop_descrs[i] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
            if (!loop_descrs[i]) {
                return quad_resolve_descrs_fail(loop_descrs, 3);
            }
        }
        else {
            Py_INCREF(given_descrs[i]);
            loop_descrs[i] = given_descrs[i];
        }
    }

    // Set up output descriptor
    if (given_descrs[2] == NULL) {
        loop_descrs[2] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
        if (!loop_descrs[2]) {
            return quad_resolve_descrs_fail(loop_descrs, 3);
        }
    }
    else {
        QuadPrecDTypeObject *descr_out = (QuadPrecDTypeObject *)given_descrs[2];
        if (descr_out->backend != target_backend) {
            loop_descrs[2] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
            if (!loop_descrs[2]) {
                return quad_resolve_descrs_fail(loop_descrs, 3);
            }
        }
        else {
            Py_INCREF(given_descrs[2]);
            loop_descrs[2] = given_descrs[2];
        }
    }
    return casting;
}

template <binary_op_quad_def sleef_op, binary_op_longdouble_def longdouble_op>
int
quad_generic_binop_strided_loop_unaligned(PyArrayMethod_Context *context, char *const data[],
                                          npy_intp const dimensions[], npy_intp const strides[],
                                          NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0], *in2_ptr = data[1];
    char *out_ptr = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;
    quad_value in1, in2, out;
    while (N--) {
        quad_value_load(&in1, in1_ptr, backend);
        quad_value_load(&in2, in2_ptr, backend);
        if (backend == BACKEND_SLEEF) {
            out.sleef_value = sleef_op(&in1.sleef_value, &in2.sleef_value);
        }
        else {
            out.longdouble_value = longdouble_op(&in1.longdouble_value, &in2.longdouble_value);
        }
        quad_value_store(out_ptr, &out, backend);

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out_ptr += out_stride;
    }
    return 0;
}

template <binary_op_quad_def sleef_op, binary_op_longdouble_def longdouble_op>
int
quad_generic_binop_strided_loop_aligned(PyArrayMethod_Context *context, char *const data[],
                                        npy_intp const dimensions[], npy_intp const strides[],
                                        NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0], *in2_ptr = data[1];
    char *out_ptr = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;

    while (N--) {
        if (backend == BACKEND_SLEEF) {
            *(Sleef_quad *)out_ptr = sleef_op((Sleef_quad *)in1_ptr, (Sleef_quad *)in2_ptr);
        }
        else {
            quad_longdouble_store_aligned(
                    out_ptr, longdouble_op((long double *)in1_ptr, (long double *)in2_ptr));
        }

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out_ptr += out_stride;
    }
    return 0;
}



// Resolve descriptors for binary ops with 2 outputs (2 inputs, 2 outputs)
static NPY_CASTING
quad_binary_op_2out_resolve_descriptors(PyObject *self, PyArray_DTypeMeta *const dtypes[],
                                        PyArray_Descr *const given_descrs[],
                                        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    for (int i = 0; i < 4; i++) {
        loop_descrs[i] = NULL;
    }

    QuadPrecDTypeObject *descr_in1 = (QuadPrecDTypeObject *)given_descrs[0];
    QuadPrecDTypeObject *descr_in2 = (QuadPrecDTypeObject *)given_descrs[1];
    QuadBackendType target_backend;

    // Determine target backend and if casting is needed
    NPY_CASTING casting = NPY_NO_CASTING;
    if (descr_in1->backend != descr_in2->backend) {
        target_backend = BACKEND_LONGDOUBLE;
        casting = NPY_SAFE_CASTING;
    }
    else {
        target_backend = descr_in1->backend;
    }

    // Set up input descriptors, casting if necessary
    for (int i = 0; i < 2; i++) {
        if (((QuadPrecDTypeObject *)given_descrs[i])->backend != target_backend) {
            loop_descrs[i] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
            if (!loop_descrs[i]) {
                return quad_resolve_descrs_fail(loop_descrs, 4);
            }
        }
        else {
            Py_INCREF(given_descrs[i]);
            loop_descrs[i] = given_descrs[i];
        }
    }

    // Set up output descriptors (2 outputs for divmod)
    for (int i = 2; i < 4; i++) {
        if (given_descrs[i] == NULL) {
            loop_descrs[i] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
            if (!loop_descrs[i]) {
                return quad_resolve_descrs_fail(loop_descrs, 4);
            }
        }
        else {
            QuadPrecDTypeObject *descr_out = (QuadPrecDTypeObject *)given_descrs[i];
            if (descr_out->backend != target_backend) {
                loop_descrs[i] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
                if (!loop_descrs[i]) {
                    return quad_resolve_descrs_fail(loop_descrs, 4);
                }
            }
            else {
                Py_INCREF(given_descrs[i]);
                loop_descrs[i] = given_descrs[i];
            }
        }
    }
    return casting;
}

// Strided loop for binary ops with 2 outputs (unaligned)
template <binary_op_2out_quad_def sleef_op, binary_op_2out_longdouble_def longdouble_op>
int
quad_generic_binop_2out_strided_loop_unaligned(PyArrayMethod_Context *context, char *const data[],
                                               npy_intp const dimensions[], npy_intp const strides[],
                                               NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0], *in2_ptr = data[1];
    char *out1_ptr = data[2], *out2_ptr = data[3];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out1_stride = strides[2];
    npy_intp out2_stride = strides[3];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;
    quad_value in1, in2, out1, out2;
    while (N--) {
        quad_value_load(&in1, in1_ptr, backend);
        quad_value_load(&in2, in2_ptr, backend);
        if (backend == BACKEND_SLEEF) {
            sleef_op(&in1.sleef_value, &in2.sleef_value, &out1.sleef_value, &out2.sleef_value);
        }
        else {
            longdouble_op(&in1.longdouble_value, &in2.longdouble_value, 
                         &out1.longdouble_value, &out2.longdouble_value);
        }
        quad_value_store(out1_ptr, &out1, backend);
        quad_value_store(out2_ptr, &out2, backend);

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out1_ptr += out1_stride;
        out2_ptr += out2_stride;
    }
    return 0;
}

// Strided reduce loop for binary ops with 2 outputs (unaligned)
template <reduce_op_2out_quad_def sleef_op, reduce_op_2out_longdouble_def longdouble_op>
int
quad_generic_binop_2out_strided_reduce_loop_unaligned(PyArrayMethod_Context *context, char *const data[],
                                                      npy_intp const dimensions[], npy_intp const strides[],
                                                      NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *acc1_ptr = data[0], *acc2_ptr = data[1];
    char *in_ptr = data[2];
    char *out1_ptr = data[3], *out2_ptr = data[4];
    npy_intp acc1_stride = strides[0];
    npy_intp acc2_stride = strides[1];
    npy_intp in_stride = strides[2];
    npy_intp out1_stride = strides[3];
    npy_intp out2_stride = strides[4];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;
    quad_value acc1, acc2, in, out1, out2;

    if (acc1_ptr == out1_ptr && acc2_ptr == out2_ptr && acc1_stride == 0
            && acc2_stride == 0 && out1_stride == 0 && out2_stride == 0) {
        quad_value_load(&acc1, acc1_ptr, backend);
        quad_value_load(&acc2, acc2_ptr, backend);
        if (backend == BACKEND_SLEEF) {
            while (N--) {
                quad_value_load(&in, in_ptr, backend);
                sleef_op(&acc1.sleef_value, &acc2.sleef_value, &in.sleef_value,
                         &acc1.sleef_value, &acc2.sleef_value);
                in_ptr += in_stride;
            }
        }
        else {
            while (N--) {
                quad_value_load(&in, in_ptr, backend);
                longdouble_op(&acc1.longdouble_value, &acc2.longdouble_value, &in.longdouble_value,
                              &acc1.longdouble_value, &acc2.longdouble_value);
                in_ptr += in_stride;
            }
        }
        quad_value_store(out1_ptr, &acc1, backend);
        quad_value_store(out2_ptr, &acc2, backend);
        return 0;
    }

    while (N--) {
        quad_value_load(&acc1, acc1_ptr, backend);
        quad_value_load(&acc2, acc2_ptr, backend);
        quad_value_load(&in, in_ptr, backend);
        if (backend == BACKEND_SLEEF) {
            sleef_op(&acc1.sleef_value, &acc2.sleef_value, &in.sleef_value,
                     &out1.sleef_value, &out2.sleef_value);
        }
        else {
            longdouble_op(&acc1.longdouble_value, &acc2.longdouble_value, &in.longdouble_value,
                          &out1.longdouble_value, &out2.longdouble_value);
        }
        quad_value_store(out1_ptr, &out1, backend);
        quad_value_store(out2_ptr, &out2, backend);

        acc1_ptr += acc1_stride;
        acc2_ptr += acc2_stride;
        in_ptr += in_stride;
        out1_ptr += out1_stride;
        out2_ptr += out2_stride;
    }
    return 0;
}

// Strided loop for binary ops with 2 outputs (aligned)
template <binary_op_2out_quad_def sleef_op, binary_op_2out_longdouble_def longdouble_op>
int
quad_generic_binop_2out_strided_loop_aligned(PyArrayMethod_Context *context, char *const data[],
                                             npy_intp const dimensions[], npy_intp const strides[],
                                             NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0], *in2_ptr = data[1];
    char *out1_ptr = data[2], *out2_ptr = data[3];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out1_stride = strides[2];
    npy_intp out2_stride = strides[3];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;

    while (N--) {
        if (backend == BACKEND_SLEEF) {
            sleef_op((Sleef_quad *)in1_ptr, (Sleef_quad *)in2_ptr, 
                    (Sleef_quad *)out1_ptr, (Sleef_quad *)out2_ptr);
        }
        else {
            long double out1, out2;
            longdouble_op((long double *)in1_ptr, (long double *)in2_ptr, &out1, &out2);
            quad_longdouble_store_aligned(out1_ptr, out1);
            quad_longdouble_store_aligned(out2_ptr, out2);
        }

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out1_ptr += out1_stride;
        out2_ptr += out2_stride;
    }
    return 0;
}

// Strided reduce loop for binary ops with 2 outputs (aligned)
template <reduce_op_2out_quad_def sleef_op, reduce_op_2out_longdouble_def longdouble_op,
          reduce_pair_op_2out_quad_def sleef_pair_op>
int
quad_generic_binop_2out_strided_reduce_loop_aligned(PyArrayMethod_Context *context, char *const data[],
                                                    npy_intp const dimensions[], npy_intp const strides[],
                                                    NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *acc1_ptr = data[0], *acc2_ptr = data[1];
    char *in_ptr = data[2];
    char *out1_ptr = data[3], *out2_ptr = data[4];
    npy_intp acc1_stride = strides[0];
    npy_intp acc2_stride = strides[1];
    npy_intp in_stride = strides[2];
    npy_intp out1_stride = strides[3];
    npy_intp out2_stride = strides[4];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;

    if (acc1_ptr == out1_ptr && acc2_ptr == out2_ptr && acc1_stride == 0
            && acc2_stride == 0 && out1_stride == 0 && out2_stride == 0) {
        if (backend == BACKEND_SLEEF) {
            Sleef_quad acc1 = *(Sleef_quad *)acc1_ptr;
            Sleef_quad acc2 = *(Sleef_quad *)acc2_ptr;
            for (; N >= 2; N -= 2) {
                sleef_pair_op(&acc1, &acc2, (Sleef_quad *)in_ptr, (Sleef_quad *)(in_ptr + in_stride),
                              &acc1, &acc2);
                in_ptr += 2 * in_stride;
            }
            if (N) {
                sleef_op(&acc1, &acc2, (Sleef_quad *)in_ptr, &acc1, &acc2);
            }
            *(Sleef_quad *)out1_ptr = acc1;
            *(Sleef_quad *)out2_ptr = acc2;
        }
        else {
            long double acc1 = *(long double *)acc1_ptr;
            long double acc2 = *(long double *)acc2_ptr;
            while (N--) {
                longdouble_op(&acc1, &acc2, (long double *)in_ptr, &acc1, &acc2);
                in_ptr += in_stride;
            }
            quad_longdouble_store_aligned(out1_ptr, acc1);
            quad_longdouble_store_aligned(out2_ptr, acc2);
        }
        return 0;
    }

    while (N--) {
        if (backend == BACKEND_SLEEF) {
            sleef_op((Sleef_quad *)acc1_ptr, (Sleef_quad *)acc2_ptr, (Sleef_quad *)in_ptr,
                    (Sleef_quad *)out1_ptr, (Sleef_quad *)out2_ptr);
        }
        else {
            long double out1, out2;
            longdouble_op((long double *)acc1_ptr, (long double *)acc2_ptr, (long double *)in_ptr, &out1, &out2);
            quad_longdouble_store_aligned(out1_ptr, out1);
            quad_longdouble_store_aligned(out2_ptr, out2);
        }

        acc1_ptr += acc1_stride;
        acc2_ptr += acc2_stride;
        in_ptr += in_stride;
        out1_ptr += out1_stride;
        out2_ptr += out2_stride;
    }
    return 0;
}

// get_reduction_loop for binary ops with 2 outputs
template <reduce_op_2out_quad_def sleef_op, reduce_op_2out_longdouble_def longdouble_op,
          reduce_pair_op_2out_quad_def sleef_pair_op>
static int
quad_generic_binop_2out_get_reduction_loop(PyArrayMethod_Context *NPY_UNUSED(context),
                                           int aligned, int NPY_UNUSED(move_references),
                                           const npy_intp *NPY_UNUSED(strides),
                                           PyArrayMethod_StridedLoop **out_loop,
                                           NpyAuxData **out_transferdata,
                                           NPY_ARRAYMETHOD_FLAGS *flags)
{
    if (aligned) {
        *out_loop = &quad_generic_binop_2out_strided_reduce_loop_aligned<sleef_op, longdouble_op, sleef_pair_op>;
    }
    else {
        *out_loop = &quad_generic_binop_2out_strided_reduce_loop_unaligned<sleef_op, longdouble_op>;
    }
    *out_transferdata = NULL;
    *flags = (NPY_ARRAYMETHOD_FLAGS)0;
    return 0;
}

// todo: I'll preferrable get all this code duplication in templates later
// resolve descriptors for ldexp (QuadPrecDType, int) -> QuadPrecDType
static NPY_CASTING
quad_ldexp_resolve_descriptors(PyObject *self, PyArray_DTypeMeta *const dtypes[],
                               PyArray_Descr *const given_descrs[],
                               PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    for (int i = 0; i < 3; i++) {
        loop_descrs[i] = NULL;
    }

    QuadPrecDTypeObject *descr_in1 = (QuadPrecDTypeObject *)given_descrs[0];
    QuadBackendType target_backend = descr_in1->backend;

    // Input 0: QuadPrecDType
    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    // Input 1: Use NPY_INTP to match the registered PyArray_IntpDType
    loop_descrs[1] = PyArray_DescrFromType(NPY_INTP);
    if (!loop_descrs[1]) {
        return quad_resolve_descrs_fail(loop_descrs, 3);
    }

    // Output: QuadPrecDType with same backend as input
    if (given_descrs[2] == NULL) {
        loop_descrs[2] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
        if (!loop_descrs[2]) {
            return quad_resolve_descrs_fail(loop_descrs, 3);
        }
    } else {
        QuadPrecDTypeObject *descr_out = (QuadPrecDTypeObject *)given_descrs[2];
        if (descr_out->backend != target_backend) {
            loop_descrs[2] = (PyArray_Descr *)new_quaddtype_instance(target_backend);
            if (!loop_descrs[2]) {
                return quad_resolve_descrs_fail(loop_descrs, 3);
            }
        } else {
            Py_INCREF(given_descrs[2]);
            loop_descrs[2] = given_descrs[2];
        }
    }
    // Return SAFE_CASTING to allow conversion from other integer types to intp
    return NPY_SAFE_CASTING;
}

// Strided loop for ldexp (unaligned)
template <ldexp_op_quad_def sleef_op, ldexp_op_longdouble_def longdouble_op>
int
quad_ldexp_strided_loop_unaligned(PyArrayMethod_Context *context, char *const data[],
                                  npy_intp const dimensions[], npy_intp const strides[],
                                  NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0];
    char *in2_ptr = data[1];
    char *out_ptr = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;
    quad_value in1, out;
    npy_intp in2_intp;  // Platform-native integer (int64 on 64-bit, int32 on 32-bit)
    while (N--) {
        quad_value_load(&in1, in1_ptr, backend);
        memcpy(&in2_intp, in2_ptr, sizeof(npy_intp));
        
        int exp_value = (int)in2_intp;
        
        if (backend == BACKEND_SLEEF) {
            out.sleef_value = sleef_op(&in1.sleef_value, &exp_value);
        } else {
            out.longdouble_value = longdouble_op(&in1.longdouble_value, &exp_value);
        }
        quad_value_store(out_ptr, &out, backend);

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out_ptr += out_stride;
    }
    return 0;
}

// Strided loop for ldexp (aligned)
template <ldexp_op_quad_def sleef_op, ldexp_op_longdouble_def longdouble_op>
int
quad_ldexp_strided_loop_aligned(PyArrayMethod_Context *context, char *const data[],
                                npy_intp const dimensions[], npy_intp const strides[],
                                NpyAuxData *auxdata)
{
    npy_intp N = dimensions[0];
    char *in1_ptr = data[0]; 
    char *in2_ptr = data[1];
    char *out_ptr = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    QuadPrecDTypeObject *descr = (QuadPrecDTypeObject *)context->descriptors[0];
    QuadBackendType backend = descr->backend;

    while (N--) {
        npy_intp exp_intp = *(npy_intp *)in2_ptr;
        int exp_value = (int)exp_intp;
        
        if (backend == BACKEND_SLEEF) {
            *(Sleef_quad *)out_ptr = sleef_op((Sleef_quad *)in1_ptr, &exp_value);
        } else {
            quad_longdouble_store_aligned(
                    out_ptr, longdouble_op((long double *)in1_ptr, &exp_value));
        }

        in1_ptr += in1_stride;
        in2_ptr += in2_stride;
        out_ptr += out_stride;
    }
    return 0;
}

// Create ldexp ufunc
template <ldexp_op_quad_def sleef_op, ldexp_op_longdouble_def longdouble_op>
int
create_quad_ldexp_ufunc(PyObject *numpy, const char *ufunc_name)
{
    PyObject *ufunc = PyObject_GetAttrString(numpy, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }

    PyArray_DTypeMeta *dtypes[3] = {&QuadPrecDType, &PyArray_IntpDType, &QuadPrecDType};

    PyType_Slot slots[] = {
            {NPY_METH_resolve_descriptors, (void *)&quad_ldexp_resolve_descriptors},
            {NPY_METH_strided_loop,
             (void *)&quad_ldexp_strided_loop_aligned<sleef_op, longdouble_op>},
            {NPY_METH_unaligned_strided_loop,
             (void *)&quad_ldexp_strided_loop_unaligned<sleef_op, longdouble_op>},
            {0, NULL}};

    PyArrayMethod_Spec Spec = {
            .name = "quad_ldexp",
            .nin = 2,
            .nout = 1,
            .casting = NPY_NO_CASTING,
            .flags = (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_SUPPORTS_UNALIGNED | NPY_METH_IS_REORDERABLE),
            .dtypes = dtypes,
            .slots = slots,
    };

    if (PyUFunc_AddLoopFromSpec(ufunc, &Spec) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }

    PyObject *promoter_capsule =
            PyCapsule_New((void *)&quad_ldexp_promoter, "numpy._ufunc_promoter", NULL);
    if (promoter_capsule == NULL) {
        Py_DECREF(ufunc);
        return -1;
    }

    PyObject *DTypes = PyTuple_Pack(3, &QuadPrecDType, &PyArrayDescr_Type, &PyArrayDescr_Type);
    if (DTypes == NULL) {
        Py_DECREF(promoter_capsule);
        Py_DECREF(ufunc);
        return -1;
    }

    if (PyUFunc_AddPromoter(ufunc, DTypes, promoter_capsule) < 0) {
        Py_DECREF(promoter_capsule);
        Py_DECREF(DTypes);
        Py_DECREF(ufunc);
        return -1;
    }
    Py_DECREF(promoter_capsule);
    Py_DECREF(DTypes);
    Py_DECREF(ufunc);
    return 0;
}

// Create binary ufunc with 2 outputs
template <binary_op_2out_quad_def sleef_op, binary_op_2out_longdouble_def longdouble_op>
int
create_quad_binary_2out_ufunc(PyObject *numpy, const char *ufunc_name,
                              PyArrayMethod_GetLoop *get_reduction_loop = NULL)
{
    PyObject *ufunc = PyObject_GetAttrString(numpy, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }

    // 2 inputs, 2 outputs
    PyArray_DTypeMeta *dtypes[4] = {&QuadPrecDType, &QuadPrecDType, &QuadPrecDType, &QuadPrecDType};

    PyType_Slot slots[] = {
            {NPY_METH_resolve_descriptors, (void *)&quad_binary_op_2out_resolve_descriptors},
            {NPY_METH_strided_loop,
             (void *)&quad_generic_binop_2out_strided_loop_aligned<sleef_op, longdouble_op>},
            {NPY_METH_unaligned_strided_loop,
             (void *)&quad_generic_binop_2out_strided_loop_unaligned<sleef_op, longdouble_op>},
            {0, NULL},  // filled with NPY_METH_get_reduction_loop if given
            {0, NULL}};
#ifdef NPY_METH_get_reduction_loop
    if (get_reduction_loop != NULL) {
        slots[3] = {NPY_METH_get_reduction_loop, (void *)get_reduction_loop};
    }
#endif

    PyArrayMethod_Spec Spec = {
            .name = "quad_binop_2out",
            .nin = 2,
            .nout = 2,
            .casting = NPY_NO_CASTING,
            .flags = (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_SUPPORTS_UNALIGNED | NPY_METH_IS_REORDERABLE),
            .dtypes = dtypes,
            .slots = slots,
    };

    if (PyUFunc_AddLoopFromSpec(ufunc, &Spec) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }

    if (quad_add_promoters(ufunc) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }
    Py_DECREF(ufunc);
    return 0;
}

template <binary_op_quad_def sleef_op, binary_op_longdouble_def longdouble_op>
int
create_quad_binary_ufunc(PyObject *numpy, const char *ufunc_name)
{
    PyObject *ufunc = PyObject_GetAttrString(numpy, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }

    PyArray_DTypeMeta *dtypes[3] = {&QuadPrecDType, &QuadPrecDType, &QuadPrecDType};

    PyType_Slot slots[] = {
            {NPY_METH_resolve_descriptors, (void *)&quad_binary_op_resolve_descriptors},
            {NPY_METH_strided_loop,
             (void *)&quad_generic_binop_strided_loop_aligned<sleef_op, longdouble_op>},
            {NPY_METH_unaligned_strided_loop,
             (void *)&quad_generic_binop_strided_loop_unaligned<sleef_op, longdouble_op>},
            {0, NULL}};

    PyArrayMethod_Spec Spec = {
            .name = "quad_binop",
            .nin = 2,
            .nout = 1,
            .casting = NPY_NO_CASTING,
            .flags = (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_SUPPORTS_UNALIGNED | NPY_METH_IS_REORDERABLE),
            .dtypes = dtypes,
            .slots = slots,
    };

    if (PyUFunc_AddLoopFromSpec(ufunc, &Spec) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }

    if (quad_add_promoters(ufunc) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }
    Py_DECREF(ufunc);
    return 0;
}


int
init_quad_binary_ops(PyObject *numpy)
{
    if (create_quad_binary_ufunc<quad_add, ld_add>(numpy, "add") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_sub, ld_sub>(numpy, "subtract") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_mul, ld_mul>(numpy, "multiply") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_div, ld_div>(numpy, "divide") < 0) {
        return -1;
    }
    // Note: true_divide is an alias to divide in NumPy for floating-point types
    // No need to register separately
    if (create_quad_binary_ufunc<quad_floor_divide, ld_floor_divide>(numpy, "floor_divide") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_pow, ld_pow>(numpy, "power") < 0) {
        return -1;
    }
    // float_power uses the same implementation as power for floating-point types
    // The only difference is that float_power promotes integer inputs to float (quaddtype is already float)
    if (create_quad_binary_ufunc<quad_pow, ld_pow>(numpy, "float_power") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_mod, ld_mod>(numpy, "mod") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_fmod, ld_fmod>(numpy, "fmod") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_minimum, ld_minimum>(numpy, "minimum") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_maximum, ld_maximum>(numpy, "maximum") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_fmin, ld_fmin>(numpy, "fmin") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_fmax, ld_fmax>(numpy, "fmax") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_atan2, ld_atan2>(numpy, "arctan2") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_copysign, ld_copysign>(numpy, "copysign") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_nextafter, ld_nextafter>(numpy, "nextafter") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_logaddexp, ld_logaddexp>(numpy, "logaddexp") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_logaddexp2, ld_logaddexp2>(numpy, "logaddexp2") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_heaviside, ld_heaviside>(numpy, "heaviside") < 0) {
        return -1;
    }
    if (create_quad_binary_ufunc<quad_hypot, ld_hypot>(numpy, "hypot") < 0) {
        return -1;
    }
    if (create_quad_binary_2out_ufunc<quad_divmod, ld_divmod>(numpy, "divmod") < 0) {
        return -1;
    }
#ifdef NPY_METH_get_reduction_loop
    // minimummaximum needs NumPy 2.6
    if (PyArray_RUNTIME_VERSION >= NPY_2_6_API_VERSION) {
        // The minimummaximum ufunc is not exposed at the top-level as np.minimummaximum
        PyObject *umath = PyImport_ImportModule("numpy._core.umath");
        if (umath == NULL) {
            return -1;
        }
        int res = create_quad_binary_2out_ufunc<quad_minimummaximum, ld_minimummaximum>(
                umath, "minimummaximum",
                &quad_generic_binop_2out_get_reduction_loop<quad_minimummaximum_reduce, ld_minimummaximum_reduce,
                                                            quad_minimummaximum_reduce_pair>);
        Py_DECREF(umath);
        if (res < 0) {
            return -1;
        }
    }
#endif
    if (create_quad_ldexp_ufunc<quad_ldexp, ld_ldexp>(numpy, "ldexp") < 0) {
        return -1;
    }
    return 0;
}
