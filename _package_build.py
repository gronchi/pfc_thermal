"""Keep private machine settings out of Python distributions."""
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [module for module in modules
                if module[:2] != ("pfc_thermal.diiid", "local_settings")]
