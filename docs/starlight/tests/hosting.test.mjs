import assert from 'node:assert/strict';
import test from 'node:test';
import { scopeHTML } from '../src/lib/site/build.mjs';
import { sitePath } from '../src/lib/site/urls.mjs';

test('version routes preserve queries, fragments, external URLs, and already scoped paths', () => {
  const base = '/v0.5.0/';
  for (const [source, expected] of [
    ['/', '/v0.5.0/'],
    ['/concepts/models/?case=claims#example', '/v0.5.0/concepts/models/?case=claims#example'],
    ['/v0.5.0/evidence/selected.json', '/v0.5.0/evidence/selected.json'],
    ['//cdn.example.invalid/file', '//cdn.example.invalid/file'],
    ['https://example.invalid/', 'https://example.invalid/'],
    ['#selection', '#selection'],
    ['?case=tickets', '?case=tickets'],
  ])
    assert.equal(sitePath(source, base), expected);
});

test('hosted HTML rewrites actual attributes, including no-JS and template content, without touching code', () => {
  const source = `<!doctype html><html><head><script>const example = '<a href="/unchanged/">';</script></head><body>
<a href='/installation/?a=1&amp;b=2#install'>Guide</a><img src="/_astro/logo.svg">
<noscript><a href="/data-types/number/">Number</a></noscript>
<template><a href="/evidence/">Proofs</a></template>
<pre><code>&lt;a href="/literal/"&gt;</code></pre>
<a href="/latest/concepts/models/">Already scoped</a></body></html>`;
  const result = scopeHTML(source, '/latest/');
  assert.match(result, /href="\/latest\/installation\/\?a=1&amp;b=2#install"/);
  assert.match(result, /src="\/latest\/_astro\/logo.svg"/);
  assert.match(result, /<noscript><a href="\/latest\/data-types\/number\/">/);
  assert.match(result, /<template><a href="\/latest\/evidence\/">/);
  assert.ok(result.includes(`const example = '<a href="/unchanged/">';`));
  assert.ok(result.includes('&lt;a href="/literal/"&gt;'));
  assert.ok(result.includes('href="/latest/concepts/models/"'));
  assert.equal(scopeHTML(source, '/'), source);
});
