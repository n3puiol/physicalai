# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Built-in stdlib worker runtime launched inside isolated environments.

This folder doubles as an isolated entrypoint (``__main__.py``) executed inside
worker environments (Python 3.10+). Its modules must depend only on the Python
standard library, importing ``numpy`` lazily only when a binary frame actually
carries array buffers.
"""
