// Ilma Code — উত্তর থেকে প্রজেক্টের ফাইল বের করা আর চালানোর জন্য HTML বানানো।
// (website-এর web/project.js-এর একই নিয়ম)

import 'api.dart';

class ProjectFile {
  ProjectFile(this.path, this.lang, this.code);

  final String path;
  final String lang;
  final String code;
}

/// "../", শুরুর "/" এসব সরিয়ে নিরাপদ relative path বানানো।
String? cleanPath(String p) {
  final segs = <String>[];
  for (final s in p.replaceAll(r'\', '/').split('/')) {
    if (s.isEmpty || s == '.') continue;
    if (s == '..') {
      if (segs.isNotEmpty) segs.removeLast();
      continue;
    }
    segs.add(s);
  }
  return segs.isEmpty ? null : segs.join('/');
}

/// ```python filename=app/main.py  অথবা  ```python main.py  → ফাইলের নাম
String? infoToFile(String info) {
  final m = RegExp(r'filename=("?)([^\s"]+)\1').firstMatch(info);
  if (m != null) return cleanPath(m.group(2)!);
  final parts = info.trim().split(RegExp(r'\s+'));
  if (parts.length >= 2 && RegExp(r'[./]').hasMatch(parts[1])) {
    return cleanPath(parts[1]);
  }
  if (parts.length == 1 &&
      RegExp(r'^[\w-]+\.\w+$|^[\w.-]+/[\w./-]+$').hasMatch(parts[0]) &&
      parts[0].contains('.')) {
    return cleanPath(parts[0]);
  }
  return null;
}

/// একটা উত্তরের সব ফাইল ব্লক (বন্ধ না হওয়া শেষ ব্লক বাদ)।
List<ProjectFile> parseFiles(String text) {
  final files = <ProjectFile>[];
  final parts = text.split('```');
  final closed = parts.length.isOdd ? parts.length : parts.length - 1;
  for (var i = 1; i < closed; i += 2) {
    final part = parts[i];
    final nl = part.indexOf('\n');
    if (nl == -1) continue;
    final info = part.substring(0, nl);
    final path = infoToFile(info);
    if (path == null) continue;
    files.add(
      ProjectFile(
        path,
        info.trim().split(RegExp(r'\s+')).first,
        part.substring(nl + 1).replaceAll(RegExp(r'\n$'), ''),
      ),
    );
  }
  return files;
}

/// পুরো চ্যাটের ফাইল একসাথে — পরে লেখা ফাইল আগেরটাকে বদলে দেয়।
Map<String, String> mergeFiles(Iterable<ChatMessage> messages) {
  final map = <String, String>{};
  for (final m in messages) {
    if (m.role != 'assistant' || m.error) continue;
    for (final f in parseFiles(m.content)) {
      map[f.path] = f.code;
    }
  }
  return map;
}

String? findEntry(Map<String, String> files) {
  final htmls =
      files.keys
          .where(
            (p) =>
                RegExp(r'(^|/)index\.html?$', caseSensitive: false).hasMatch(p),
          )
          .toList()
        ..sort((a, b) => a.split('/').length.compareTo(b.split('/').length));
  return htmls.isEmpty ? null : htmls.first;
}

String? _resolve(String baseDir, String href) {
  if (href.isEmpty ||
      RegExp(r'^([a-z]+:|//|#|data:)', caseSensitive: false).hasMatch(href)) {
    return null;
  }
  final clean = href.split(RegExp(r'[?#]')).first;
  return cleanPath(clean.startsWith('/') ? clean : '$baseDir/$clean');
}

/// index.html-এ লাগানো CSS আর JS ফাইল ভেতরে বসিয়ে একটা চালানোর মতো HTML।
String? buildPreview(Map<String, String> files) {
  final entry = findEntry(files);
  if (entry == null) return null;
  final baseDir = entry.contains('/')
      ? entry.substring(0, entry.lastIndexOf('/'))
      : '';
  var html = files[entry]!;

  html = html.replaceAllMapped(RegExp(r'<link\b[^>]*>', caseSensitive: false), (
    m,
  ) {
    final tag = m[0]!;
    if (!RegExp(
      r'''rel\s*=\s*["']?stylesheet''',
      caseSensitive: false,
    ).hasMatch(tag)) {
      return tag;
    }
    final href = RegExp(
      r'''href\s*=\s*["']([^"']+)["']''',
      caseSensitive: false,
    ).firstMatch(tag)?.group(1);
    final css = href == null ? null : files[_resolve(baseDir, href)];
    return css == null ? tag : '<style>\n$css\n</style>';
  });

  final scriptTag = RegExp(
    r'''<script\b([^>]*)\bsrc\s*=\s*["']([^"']+)["']([^>]*)>\s*</script>''',
    caseSensitive: false,
  );
  html = html.replaceAllMapped(scriptTag, (m) {
    final js = files[_resolve(baseDir, m[2]!)];
    if (js == null) return m[0]!;
    final type = RegExp(
      r'''type\s*=\s*["']([^"']+)["']''',
      caseSensitive: false,
    ).firstMatch('${m[1]} ${m[3]}')?.group(1);
    return '<script${type == null ? '' : ' type="$type"'}>\n$js\n</script>';
  });
  return html;
}

bool isRunnableHtml(String lang, String? path, String code) =>
    RegExp(r'^html?$', caseSensitive: false).hasMatch(lang) ||
    RegExp(r'\.html?$', caseSensitive: false).hasMatch(path ?? '') ||
    RegExp(r'^\s*(<!doctype html|<html)', caseSensitive: false).hasMatch(code);
