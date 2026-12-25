/* TinyLM: a real word-level n-gram language model built in the browser from a few dozen original
   sentences. It powers the figure on the home page and the walk-through on the big-picture page. */
window.TinyLM = (function () {
  'use strict';
  var TEXT = 'the model reads the text . the model predicts the next token . the next token is a guess . a guess becomes a word . ' +
    'a word joins the sentence . the sentence grows one token at a time . the model reads the sentence again . the text becomes a list of tokens . ' +
    'a token becomes a vector . a vector carries the meaning of a word . the meaning of a word depends on the sentence . attention reads the sentence . ' +
    'attention finds the words that matter . the words that matter shape the next token . each layer refines the vector . the last layer scores every word . ' +
    'the scores become a list of chances . the model picks a word by chance . a low temperature picks the likely word . a high temperature picks a surprising word . ' +
    'the likely word is a safe guess . a surprising word is a bold guess . the model learns from the text . the model learns to guess the next word . ' +
    'a wrong guess becomes a small correction . a small correction changes the weights . the weights hold what the model learns . training repeats the correction a billion times . ' +
    'the model predicts a word . the word joins the text . the text grows one word at a time . each token is a small step . a small step becomes a sentence . ' +
    'a sentence becomes an answer . the answer is a list of tokens . the model reads the question . the question becomes a list of tokens . the next word depends on the question . ' +
    'attention reads the question again . the vector carries the question . each layer reads the vector . the last layer predicts the next token . every word is a guess . ' +
    'every guess depends on the text . the model picks the next word . the next word joins the answer . the answer grows one token at a time . ' +
    'a model is a list of weights . the weights shape every guess . training changes the weights one small step at a time . the model learns one token at a time . ' +
    'a vector is a list of numbers . the numbers carry the meaning . the meaning shapes the next word . the model reads , predicts and repeats .';
  var toks = TEXT.split(' '), uni = {}, bi = {}, tri = {}, vocab = [];
  toks.forEach(function (t, i) {
    if (!uni[t]) { uni[t] = 0; vocab.push(t); } uni[t]++;
    if (i > 0) { var a = toks[i - 1]; (bi[a] = bi[a] || {})[t] = (bi[a][t] || 0) + 1; }
    if (i > 1) { var k = toks[i - 2] + ' ' + toks[i - 1]; (tri[k] = tri[k] || {})[t] = (tri[k][t] || 0) + 1; }
  });
  function norm(m) { var s = 0, o = {}; Object.keys(m || {}).forEach(function (k) { s += m[k]; }); Object.keys(m || {}).forEach(function (k) { o[k] = m[k] / s; }); return o; }
  /* distribution over the next word, most likely first: a blend of two-word and one-word context counts */
  function nextDist(seq, temp) {
    var a = seq[seq.length - 1], b = seq.length > 1 ? seq[seq.length - 2] + ' ' + a : null, pb = norm(bi[a]), pt = b && tri[b] ? norm(tri[b]) : null, words = Object.keys(pb);
    var p = words.map(function (w) { return pt ? 0.65 * (pt[w] || 0) + 0.35 * pb[w] : pb[w]; });
    var logits = p.map(function (v) { return Math.log(v + 1e-9); }), q = VZ.softmax(logits, temp || 1);
    var order = VZ.range(words.length).sort(function (i, j) { return q[j] - q[i]; });
    return { words: order.map(function (i) { return words[i]; }), probs: order.map(function (i) { return q[i]; }), logits: order.map(function (i) { return logits[i]; }) };
  }
  return { tokens: toks, vocab: vocab, id: function (w) { return vocab.indexOf(w); }, nextDist: nextDist, sentences: TEXT.split(' . ').length };
})();
