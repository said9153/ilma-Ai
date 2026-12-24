import 'package:ilma_ai/api.dart';
import 'package:ilma_ai/project.dart';
import 'package:flutter_test/flutter_test.dart';

const answer = '''প্ল্যান

```
todo/
  index.html
```

```html filename=index.html
<!doctype html><html><head><link rel="stylesheet" href="style.css"></head>
<body><script src="./js/app.js"></script></body></html>
```

```css filename=style.css
body { color: red; }
```

```javascript filename=js/app.js
console.log('hi');
```

```python filename=../../etc/passwd
x = 1
```
''';

void main() {
  test('উত্তর থেকে ফাইল বের হয়, path নিরাপদ থাকে', () {
    final files = parseFiles(answer);
    expect(files.map((f) => f.path), [
      'index.html',
      'style.css',
      'js/app.js',
      'etc/passwd',
    ]);
  });

  test('বন্ধ না হওয়া শেষ ব্লক বাদ যায়', () {
    expect(parseFiles('```html filename=a.html\n<p>'), isEmpty);
  });

  test('পরের উত্তরের ফাইল আগেরটাকে বদলে দেয়', () {
    final files = mergeFiles([
      ChatMessage(role: 'assistant', content: answer),
      ChatMessage(
        role: 'assistant',
        content: '```css filename=style.css\nbody { color: blue; }\n```',
      ),
    ]);
    expect(files['style.css'], 'body { color: blue; }');
    expect(files.length, 4);
  });

  test('প্রিভিউতে CSS আর JS ভেতরে বসে যায়', () {
    final html = buildPreview(
      mergeFiles([ChatMessage(role: 'assistant', content: answer)]),
    )!;
    expect(html, contains('<style>\nbody { color: red; }\n</style>'));
    expect(html, contains("console.log('hi');"));
    expect(html, isNot(contains('href="style.css"')));
  });

  test('ফাইলের নাম চেনা যায়', () {
    expect(infoToFile('python filename=app/main.py'), 'app/main.py');
    expect(infoToFile('python main.py'), 'main.py');
    expect(infoToFile('index.html'), 'index.html');
    expect(infoToFile('python'), isNull);
  });
}
