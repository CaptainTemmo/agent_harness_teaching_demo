"""One lesson exposes one explicitly registered Python entry point."""
from dataclasses import dataclass
import inspect
import json
import math
from typing import Callable


@dataclass(frozen=True)
class Lesson:
    meta: dict
    run: Callable
    check: Callable


LESSONS: dict[str, Lesson] = {}


def lesson(slug, group, title, english, concept, question, answer, guide, sample, check):
    def register(function):
        if slug in LESSONS:
            raise ValueError(f"课程重复 {slug}")
        inspect.signature(function).bind(**sample)
        fields = dict(id=slug, group=group, title=title, english=english,
                      concept=concept, question=question, answer=answer,
                      guide=guide, sample=sample, function=function.__name__,
                      file=function.__module__ + ".py")
        LESSONS[slug] = Lesson(fields, function, check)
        return function
    return register


def source_for(function):
    visited = set()
    snippets = []

    def visit(item):
        if item in visited:
            return
        visited.add(item)
        lines = inspect.getsource(item).splitlines()
        start = next(index for index, line in enumerate(lines)
                     if line.startswith(("def ", "class ")))
        snippets.append("\n".join(lines[start:]))
        functions = [item] if inspect.isfunction(item) else [
            method for _, method in inspect.getmembers(item, inspect.isfunction)]
        for method in functions:
            for dependency in inspect.getclosurevars(method).globals.values():
                if (inspect.isfunction(dependency) or inspect.isclass(dependency)) and (
                    dependency.__module__ == function.__module__
                ):
                    visit(dependency)

    visit(function)
    return "\n\n\n".join(snippets)


def validate(value, depth=0):
    if depth > 10:
        raise ValueError("参数层级过深")
    if isinstance(value, (dict, list)):
        if len(value) > 512:
            raise ValueError("单个数组或对象最多 512 项")
        for child in value.values() if isinstance(value, dict) else value:
            validate(child, depth + 1)
    if type(value) is int and value.bit_length() > 128:
        raise ValueError("整数超过演示范围")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("请输入有限数值")


def execute(slug, args):
    item = LESSONS[slug]
    sample = item.meta["sample"]
    if not isinstance(args, dict) or args.keys() != sample.keys():
        raise ValueError("请使用示例中的参数名，且保留全部字段")
    validate(args)
    for name, default in sample.items():
        if default is not None and type(default) is not type(args[name]):
            if type(default) is float and type(args[name]) is int:
                continue
            raise ValueError(f"参数 {name} 的类型应为 {type(default).__name__}")
    original = args == sample
    output = item.run(**args)
    passed = bool(item.check(output)) if original else None
    result = dict(output=output, passed=passed, default=original)
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False)) > 200000:
        raise ValueError("输出过长，请缩小示例规模")
    return result
