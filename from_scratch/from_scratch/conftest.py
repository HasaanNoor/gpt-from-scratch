import pytest
import json

test_results = {}

@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()

    # Capture the results of the actual test execution call
    if rep.when == "call":
        marker = item.get_closest_marker('weight')
        weight = marker.args[0] if marker and marker.args else 1
        marker = item.get_closest_marker('stage')
        stage = marker.args[0] if marker and marker.args else "Score"

        test_name = item.nodeid
        test_results[test_name] = {
            "outcome": "passed" if rep.passed else ("failed" if rep.failed else "skipped"),
            "score": weight if rep.passed else 0,
            "duration": rep.duration,
            "stage": stage,
            "longrepr": str(rep.longrepr) if rep.failed else None
        }

def pytest_addoption(parser):
    parser.addoption(
        '--test',
        action='append',
        default=[],
        help='Test to run'
    )
    parser.addoption(
        '--weight',
        action='append',
        default=[],
        help='Weight for the test'
    )
    parser.addoption(
        '--stage',
        action='append',
        default=[],
        help='Stage for the test'
    )

def autolab_format(test_results):
    presentation = {'_presentation': 'semantic'}
    output = {'scores': {}, 'scoreboard': []}
    stages = {}
    timing = {}
    for test_name in test_results.keys():
        test_result = test_results[test_name]
        score = test_result['score']
        stage = test_result['stage']
        test_name = test_name.split(':')[-1]
        output['scores'][test_name] = score
        output['scoreboard'].append(score)
        d = {'passed': score > 0}
        if score == 0:
            d['hint'] = test_result['longrepr']
        stages.setdefault(stage, {})[test_name] = d
        timing[test_name] = test_result['duration']
    output['scoreboard'].append(sum(output['scoreboard']))
    presentation['stages'] = list(stages.keys()) + ['Timing']
    for k, v in stages.items():
        presentation[k] = v
    presentation['Timing'] = timing
    return json.dumps(presentation) + '\n' + json.dumps(output)


def pytest_configure(config):
    config.addinivalue_line(
        'markers', 'weight(value): assign a weight to the test.'
    )
    config.addinivalue_line(
        'markers', 'stage(name): assign a stage name to the test.'
    )

def pytest_unconfigure(config):
    print(autolab_format(test_results))
