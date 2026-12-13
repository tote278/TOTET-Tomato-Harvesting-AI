"""Kernel-released process locks for the backend and the ZED capture owner."""

import ctypes as c
from ctypes import wintypes as w
import sys
from threading import Lock

_LOCAL = {'backend': Lock(), 'capture': Lock()}


class InstanceLock:
    def __init__(self, role):
        self.name = f'Global\\TOTET_Laboro_ZED2_{role}'
        self.local = _LOCAL[role]
        self.handle = None

    def acquire(self):
        if self.handle is not None:
            return True
        if sys.platform != 'win32':
            raise OSError('Camera process locks require Windows')
        if not self.local.acquire(blocking=False):
            return False
        try:
            acquired = self._windows_acquire()
        except BaseException:
            self.local.release()
            raise
        if not acquired:
            self.local.release()
        return acquired

    def _windows_acquire(self):
        self.kernel = c.WinDLL('kernel32', use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [c.c_void_p, w.BOOL, w.LPCWSTR]
        self.kernel.CreateMutexW.restype = w.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        self.kernel.WaitForSingleObject.restype = w.DWORD
        self.kernel.ReleaseMutex.argtypes = [w.HANDLE]
        self.kernel.CloseHandle.argtypes = [w.HANDLE]
        handle = self.kernel.CreateMutexW(None, False, self.name)
        if not handle:
            raise c.WinError(c.get_last_error())
        code = self.kernel.WaitForSingleObject(handle, 0)
        if code not in (0, 0x80):  # acquired, or acquired after an abandoned owner
            self.kernel.CloseHandle(handle)
            if code == 258:
                return False
            raise OSError(f'WaitForSingleObject returned {code}')
        self.handle = handle
        return True

    def release(self):
        if self.handle is not None:
            self.kernel.ReleaseMutex(self.handle)
            self.kernel.CloseHandle(self.handle)
            self.handle = None
            self.local.release()
