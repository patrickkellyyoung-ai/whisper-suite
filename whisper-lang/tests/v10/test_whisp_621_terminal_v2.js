/**
 * WHISP-621: Whisper IDE v2 integrated terminal & build-artifact manager QA.
 *
 * Tests the terminal_v2.js module.
 */

const { TerminalInstance, TerminalManager, defaultManager } = require('../../ide/js/terminal_v2.js');

function test_terminal_creation() {
    const term = new TerminalInstance({ id: 'test-1' });
    assert(term.id === 'test-1');
    assert(term.cwd === process.cwd());
    assert(term.prompt === 'whisper> ');
    assert(term.history.length === 0);
    assert(term.output.length === 0);
    assert(term.isActive === true);
}

function test_terminal_write() {
    const term = new TerminalInstance({ id: 'test-2' });
    term.write('hello');
    assert(term.output[0] === 'hello');
    term.writeln('world');
    assert(term.output[1] === 'world\n');
}

function test_terminal_clear() {
    const term = new TerminalInstance({ id: 'test-3' });
    term.write('hello');
    term.clear();
    assert(term.output.length === 0);
}

function test_terminal_pwd() {
    const term = new TerminalInstance({ id: 'test-4' });
    const result = term.runCommand('pwd', []);
    assert(result === process.cwd());
}

function test_terminal_cd() {
    const term = new TerminalInstance({ id: 'test-5', cwd: '/home/user' });
    term.runCommand('cd', ['projects']);
    assert(term.cwd === '/home/user/projects');
    term.runCommand('cd', ['..']);
    assert(term.cwd === '/home/user');
    term.runCommand('cd', ['/tmp']);
    assert(term.cwd === '/tmp');
}

function test_terminal_ls() {
    const term = new TerminalInstance({ id: 'test-6' });
    const result = term.runCommand('ls', []);
    assert(result.includes('[DIR]'));
    assert(result.includes('src'));
    assert(result.includes('main.wh'));
}

function test_terminal_echo() {
    const term = new TerminalInstance({ id: 'test-7' });
    const result = term.runCommand('echo', ['hello', 'world']);
    assert(result === 'hello world');
}

function test_terminal_whisper_run() {
    const term = new TerminalInstance({ id: 'test-8' });
    const result = term.runCommand('whisper', ['run', 'main.wh']);
    assert(result === 'Running: main.wh');
}

function test_terminal_whisper_build() {
    const term = new TerminalInstance({ id: 'test-9' });
    const result = term.runCommand('whisper', ['build']);
    assert(result === 'Build complete: output/');
}

function test_terminal_whisper_check() {
    const term = new TerminalInstance({ id: 'test-10' });
    const result = term.runCommand('whisper', ['check']);
    assert(result === 'Check passed: 0 errors');
}

function test_terminal_help() {
    const term = new TerminalInstance({ id: 'test-11' });
    const result = term.runCommand('help', []);
    assert(result.includes('Available commands:'));
    assert(result.includes('pwd'));
    assert(result.includes('cd'));
    assert(result.includes('whisper'));
}

function test_terminal_history() {
    const term = new TerminalInstance({ id: 'test-12' });
    term.execute('echo hello');
    term.execute('echo world');
    const result = term.runCommand('history', []);
    assert(result.includes('echo hello'));
    assert(result.includes('echo world'));
}

function test_terminal_clear() {
    const term = new TerminalInstance({ id: 'test-13' });
    term.write('hello');
    term.runCommand('clear', []);
    assert(term.output.length === 0);
}

function test_terminal_manager() {
    const manager = new TerminalManager();
    const term1 = manager.create({ id: 'term-1' });
    const term2 = manager.create({ id: 'term-2' });
    assert(manager.list().length === 2);
    assert(manager.getActive().id === 'term-1');
    manager.setActive('term-2');
    assert(manager.getActive().id === 'term-2');
    manager.close('term-1');
    assert(manager.list().length === 1);
    assert(manager.getActive().id === 'term-2');
}

function test_default_manager() {
    const term = defaultManager.create({ id: 'default-1' });
    assert(defaultManager.get('default-1') === term);
    assert(defaultManager.getActive().id === 'default-1');
}

function assert(condition, message) {
    if (!condition) {
        throw new Error('Assertion failed: ' + (message || ''));
    }
}

function runTests() {
    const tests = [
        test_terminal_creation,
        test_terminal_write,
        test_terminal_clear,
        test_terminal_pwd,
        test_terminal_cd,
        test_terminal_ls,
        test_terminal_echo,
        test_terminal_whisper_run,
        test_terminal_whisper_build,
        test_terminal_whisper_check,
        test_terminal_help,
        test_terminal_history,
        test_terminal_clear,
        test_terminal_manager,
        test_default_manager,
    ];

    let passed = 0;
    let failed = 0;

    for (const test of tests) {
        try {
            test();
            console.log('✓ ' + test.name);
            passed++;
        } catch (err) {
            console.log('✗ ' + test.name + ': ' + err.message);
            failed++;
        }
    }

    console.log('\n' + passed + ' passed, ' + failed + ' failed');
    if (failed > 0) {
        process.exit(1);
    }
}

runTests();