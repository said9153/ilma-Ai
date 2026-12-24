// Ilma AI — হোম স্ক্রিন (APK-এর ডিজাইন অনুযায়ী)
// ওপরে মেনু আর Free, মাঝে 3D লোগো, "Ask anything" বার, Chat/Code কার্ড,
// মডেলের সারি আর সাম্প্রতিক কাজ।

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'app_state.dart';
import 'store.dart';
import 'theme.dart';
import 'widgets.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key, required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    return Stack(
      children: [
        const Positioned.fill(child: WaveBackdrop()),
        SafeArea(
          bottom: false,
          child: ListView(
            padding: const EdgeInsets.fromLTRB(16, 6, 16, 130),
            children: [
              _TopBar(app: app),
              const _Brand(),
              const SizedBox(height: 26),
              _Welcome(app: app),
              const SizedBox(height: 18),
              _AskBar(app: app),
              const SizedBox(height: 18),
              Row(
                children: [
                  Expanded(
                    child: _ModeCard(
                      image: 'assets/chat3d.webp',
                      title: 'Ilma Chat',
                      subtitle: 'Chat, Learn, Explore',
                      action: 'Start Chat',
                      colors: const [Color(0xFF4C1D95), Color(0xFF1E0B4B)],
                      glow: const Color(0xFFA855F7),
                      onTap: () => app.openChat('chat'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: _ModeCard(
                      image: 'assets/code3d.webp',
                      title: 'Ilma Code',
                      subtitle: 'Build, Code, Create',
                      action: 'Start Coding',
                      colors: const [Color(0xFF0B3A8C), Color(0xFF07163F)],
                      glow: const Color(0xFF38BDF8),
                      onTap: () => app.openChat('code'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 18),
              _Models(app: app),
              const SizedBox(height: 20),
              _Activity(app: app),
            ],
          ),
        ),
      ],
    );
  }
}

// ---------------------------------------------------------------------------
// পেছনের রেশমি ঢেউ আর ওপরের ডানে বড় বৃত্ত
// ---------------------------------------------------------------------------
class WaveBackdrop extends StatelessWidget {
  const WaveBackdrop({super.key});

  @override
  Widget build(BuildContext context) =>
      IgnorePointer(child: CustomPaint(painter: _WavePainter(context.cz)));
}

class _WavePainter extends CustomPainter {
  _WavePainter(this.c);

  final CzColors c;

  @override
  void paint(Canvas canvas, Size s) {
    final w = s.width;
    final strength = c.isLight ? 0.35 : (c == CzColors.dark ? 0.45 : 1.0);
    Color tint(Color col, double a) =>
        col.withAlpha((a * 255 * strength).round().clamp(0, 255));

    // ওপরের ডানে বড় বৃত্ত
    final circleCenter = Offset(w * 1.02, -w * 0.12);
    final r = w * 0.62;
    canvas.drawCircle(
      circleCenter,
      r,
      Paint()
        ..shader = RadialGradient(
          colors: [
            tint(const Color(0xFF7C4DFF), 0.30),
            tint(const Color(0xFF7C4DFF), 0.04),
          ],
        ).createShader(Rect.fromCircle(center: circleCenter, radius: r)),
    );
    canvas.drawCircle(
      circleCenter,
      r,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.5
        ..color = tint(const Color(0xFFB9A2FF), 0.45)
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 2),
    );

    // বাঁ দিকের ঢেউ
    final left = Path()
      ..moveTo(0, w * 0.45)
      ..cubicTo(w * 0.28, w * 0.55, w * 0.36, w * 0.92, w * 0.62, w * 1.06)
      ..cubicTo(w * 0.36, w * 1.02, w * 0.18, w * 0.86, 0, w * 0.86)
      ..close();
    canvas.drawPath(
      left,
      Paint()
        ..shader = LinearGradient(
          colors: [
            tint(const Color(0xFF7C3AED), 0.55),
            tint(const Color(0xFF7C3AED), 0.0),
          ],
        ).createShader(Rect.fromLTWH(0, w * 0.45, w * 0.62, w * 0.6)),
    );
    // ডান দিকের ঢেউ
    final right = Path()
      ..moveTo(w, w * 0.78)
      ..cubicTo(w * 0.8, w * 0.8, w * 0.7, w * 1.1, w * 0.45, w * 1.26)
      ..cubicTo(w * 0.72, w * 1.22, w * 0.86, w * 1.12, w, w * 1.14)
      ..close();
    canvas.drawPath(
      right,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.centerRight,
          end: Alignment.centerLeft,
          colors: [
            tint(const Color(0xFF6D28D9), 0.6),
            tint(const Color(0xFF6D28D9), 0.0),
          ],
        ).createShader(Rect.fromLTWH(w * 0.45, w * 0.78, w * 0.55, w * 0.5)),
    );
    // উজ্জ্বল রেখা
    final line = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.2
      ..color = tint(const Color(0xFFC4B5FD), 0.55)
      ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 1.5);
    canvas.drawPath(
      Path()
        ..moveTo(0, w * 0.47)
        ..cubicTo(w * 0.28, w * 0.57, w * 0.36, w * 0.92, w * 0.62, w * 1.06),
      line,
    );
    canvas.drawPath(
      Path()
        ..moveTo(w, w * 0.80)
        ..cubicTo(w * 0.8, w * 0.82, w * 0.7, w * 1.1, w * 0.45, w * 1.26),
      line,
    );
  }

  @override
  bool shouldRepaint(_WavePainter old) => old.c != c;
}

// ---------------------------------------------------------------------------
class _TopBar extends StatelessWidget {
  const _TopBar({required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Row(
      children: [
        Semantics(
          button: true,
          label: 'Open menu',
          child: GestureDetector(
            onTap: () => Scaffold.of(context).openDrawer(),
            child: Container(
              width: 50,
              height: 50,
              decoration: BoxDecoration(
                color: c.panel,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: c.borderStrong),
              ),
              child: Icon(Icons.menu_rounded, color: c.text, size: 26),
            ),
          ),
        ),
        const Spacer(),
        GestureDetector(
          onTap: () => app.goTo(AppTab.settings),
          child: Container(
            height: 42,
            padding: const EdgeInsets.symmetric(horizontal: 16),
            decoration: BoxDecoration(
              color: c.panel,
              borderRadius: BorderRadius.circular(999),
              border: Border.all(color: CzColors.gold.withAlpha(110)),
            ),
            child: Row(
              children: [
                const CrownIcon(size: 24),
                const SizedBox(width: 8),
                Text(
                  app.plansEnabled ? 'Upgrade' : 'Free',
                  style: TextStyle(
                    color: c.text,
                    fontWeight: FontWeight.w700,
                    fontSize: 15,
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _Brand extends StatelessWidget {
  const _Brand();

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    const title = TextStyle(
      fontSize: 50,
      fontWeight: FontWeight.w800,
      letterSpacing: -1.5,
      height: 1.05,
    );
    return Column(
      children: [
        Floating(
          distance: 5,
          child: Container(
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              boxShadow: [
                BoxShadow(
                  color: c.accent.withAlpha(c.isLight ? 50 : 110),
                  blurRadius: 50,
                  spreadRadius: -10,
                ),
              ],
            ),
            child: Image.asset('assets/logo.webp', width: 132, height: 132),
          ),
        ),
        Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Text('Ilma ', style: title.copyWith(color: c.text)),
            GradientText('AI', gradient: c.zenGrad, style: title),
          ],
        ),
        const SizedBox(height: 6),
        Text(
          'Smarter.  Stronger.  Together.',
          style: TextStyle(
            fontSize: 14.5,
            letterSpacing: 3,
            color: c.text.withAlpha(215),
          ),
        ),
        const SizedBox(height: 14),
        Container(
          width: 130,
          height: 2,
          decoration: BoxDecoration(
            gradient: LinearGradient(
              colors: [
                c.accent.withAlpha(0),
                c.accentText,
                c.accent.withAlpha(0),
              ],
            ),
            boxShadow: [
              BoxShadow(color: c.accent.withAlpha(180), blurRadius: 10),
            ],
          ),
        ),
      ],
    );
  }
}

class _Welcome extends StatelessWidget {
  const _Welcome({required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.end,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Welcome Back,',
                style: TextStyle(
                  fontSize: 23,
                  fontWeight: FontWeight.w500,
                  color: c.text,
                ),
              ),
              Text(
                '${app.displayName} 👋',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 38,
                  fontWeight: FontWeight.w800,
                  color: c.text,
                  height: 1.15,
                  letterSpacing: -0.5,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'What would you like to do today?',
                style: TextStyle(fontSize: 14.5, color: c.muted),
              ),
            ],
          ),
        ),
        Container(
          margin: const EdgeInsets.only(bottom: 26),
          padding: const EdgeInsets.fromLTRB(10, 8, 14, 8),
          decoration: BoxDecoration(
            color: c.panel,
            borderRadius: BorderRadius.circular(999),
            border: Border.all(color: c.border),
          ),
          child: Row(
            children: [
              const GlossyIcon(
                Icons.auto_awesome_rounded,
                from: Color(0xFFE9D5FF),
                to: Color(0xFF8B5CF6),
                size: 22,
              ),
              const SizedBox(width: 8),
              Text(
                'Your AI\nCompanion',
                style: TextStyle(
                  fontSize: 12,
                  height: 1.25,
                  color: c.text.withAlpha(220),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _AskBar extends StatefulWidget {
  const _AskBar({required this.app});

  final AppState app;

  @override
  State<_AskBar> createState() => _AskBarState();
}

class _AskBarState extends State<_AskBar> {
  final _ctrl = TextEditingController();

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  void _submit() {
    final text = _ctrl.text.trim();
    if (text.isEmpty) {
      widget.app.openChat('chat');
      return;
    }
    _ctrl.clear();
    FocusScope.of(context).unfocus();
    widget.app.openChat('chat', null, text);
  }

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Container(
      height: 64,
      padding: const EdgeInsets.only(left: 10, right: 6),
      decoration: BoxDecoration(
        color: c.panel,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: c.accent.withAlpha(150), width: 1.4),
        boxShadow: [
          BoxShadow(
            color: c.accent.withAlpha(c.isLight ? 40 : 90),
            blurRadius: 24,
            spreadRadius: -6,
          ),
        ],
      ),
      child: Row(
        children: [
          Image.asset('assets/chat3d.webp', width: 44, height: 44),
          const SizedBox(width: 8),
          Expanded(
            child: TextField(
              controller: _ctrl,
              textInputAction: TextInputAction.send,
              onSubmitted: (_) => _submit(),
              style: TextStyle(color: c.text, fontSize: 16),
              decoration: InputDecoration(
                hintText: 'Ask anything…',
                hintStyle: TextStyle(color: c.muted, fontSize: 16),
                border: InputBorder.none,
                isDense: true,
              ),
            ),
          ),
          IconButton(
            tooltip: 'Attach a file',
            icon: Transform.rotate(
              angle: 0.6,
              child: Icon(Icons.attach_file_rounded, color: c.muted),
            ),
            onPressed: () => ScaffoldMessenger.of(context).showSnackBar(
              const SnackBar(
                content: Text('File attachments are coming soon.'),
              ),
            ),
          ),
          Container(width: 1, height: 26, color: c.border),
          const SizedBox(width: 6),
          Semantics(
            button: true,
            label: 'Send',
            child: GestureDetector(
              onTap: _submit,
              child: Container(
                width: 50,
                height: 50,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  gradient: const LinearGradient(
                    colors: [Color(0xFFA855F7), Color(0xFF7C3AED)],
                  ),
                  boxShadow: [
                    BoxShadow(
                      color: const Color(0xFFA855F7).withAlpha(150),
                      blurRadius: 18,
                      spreadRadius: -4,
                    ),
                  ],
                ),
                child: const Icon(
                  Icons.chevron_right_rounded,
                  color: Colors.white,
                  size: 32,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class _ModeCard extends StatelessWidget {
  const _ModeCard({
    required this.image,
    required this.title,
    required this.subtitle,
    required this.action,
    required this.colors,
    required this.glow,
    required this.onTap,
  });

  final String image, title, subtitle, action;
  final List<Color> colors;
  final Color glow;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final bg = c.isLight
        ? [Color.lerp(Colors.white, glow, 0.16)!, Colors.white]
        : c == CzColors.dark
        ? [Color.lerp(c.panel2, glow, 0.18)!, c.panel]
        : colors;
    final fg = c.isLight ? c.text : Colors.white;
    final sub = c.isLight ? c.muted : Colors.white.withAlpha(200);
    return Semantics(
      button: true,
      label: '$title. $action',
      child: GestureDetector(
        onTap: onTap,
        child: Container(
          height: 214,
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: bg,
            ),
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: glow.withAlpha(150), width: 1.3),
            boxShadow: [
              BoxShadow(
                color: glow.withAlpha(c.isLight ? 50 : 90),
                blurRadius: 26,
                spreadRadius: -10,
                offset: const Offset(0, 10),
              ),
            ],
          ),
          clipBehavior: Clip.antiAlias,
          child: Stack(
            children: [
              Positioned(
                right: 0,
                bottom: 0,
                width: 170,
                height: 110,
                child: CustomPaint(
                  painter: WavePainter(glow.withAlpha(c.isLight ? 40 : 70)),
                ),
              ),
              Positioned(
                right: 14,
                top: 14,
                child: Container(
                  width: 10,
                  height: 10,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: glow,
                    boxShadow: [BoxShadow(color: glow, blurRadius: 10)],
                  ),
                ),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 14, 12, 14),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Center(child: Image.asset(image, height: 82, width: 82)),
                    const Spacer(),
                    FittedBox(
                      fit: BoxFit.scaleDown,
                      alignment: Alignment.centerLeft,
                      child: Text(
                        title,
                        style: TextStyle(
                          fontSize: 18,
                          fontWeight: FontWeight.w800,
                          color: fg,
                        ),
                      ),
                    ),
                    Text(
                      subtitle,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(fontSize: 13, color: sub),
                    ),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        Container(
                          width: 32,
                          height: 32,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: c.isLight
                                ? glow.withAlpha(40)
                                : Colors.white.withAlpha(22),
                            border: Border.all(color: glow.withAlpha(140)),
                          ),
                          child: Icon(
                            Icons.arrow_forward_rounded,
                            size: 18,
                            color: fg,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Flexible(
                          child: Text(
                            action,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: 14,
                              fontWeight: FontWeight.w600,
                              color: fg,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class _Models extends StatelessWidget {
  const _Models({required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final models = app.models.reversed.toList(); // Spark, Flow, Summit
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 10, 14, 14),
      decoration: BoxDecoration(
        color: c.panel,
        borderRadius: BorderRadius.circular(24),
        border: Border.all(color: c.border),
      ),
      child: Column(
        children: [
          Row(
            children: [
              const Icon(
                Icons.view_in_ar_rounded,
                color: Color(0xFFC084FC),
                size: 24,
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  'AI Models',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w700,
                    color: c.text,
                  ),
                ),
              ),
              TextButton(
                onPressed: () => app.goTo(AppTab.settings),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      'Explore All',
                      style: TextStyle(
                        color: c.isLight
                            ? c.accentText
                            : const Color(0xFFC084FC),
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(width: 4),
                    Icon(
                      Icons.arrow_forward_rounded,
                      size: 18,
                      color: c.isLight ? c.accentText : const Color(0xFFC084FC),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          if (models.isEmpty)
            Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: Text(
                'Connecting to the Ilma AI server…',
                style: TextStyle(color: c.muted),
              ),
            )
          else
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (var i = 0; i < models.length; i++) ...[
                  if (i > 0) const SizedBox(width: 8),
                  Expanded(
                    child: _ModelTile(app: app, model: models[i]),
                  ),
                ],
              ],
            ),
        ],
      ),
    );
  }
}

class _ModelTile extends StatelessWidget {
  const _ModelTile({required this.app, required this.model});

  final AppState app;
  final ModelInfo model;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final m = model;
    final info = modelInfo[m.id];
    final selected = m.id == app.selectedModel;
    final off = m.status == 'off';
    final recommended = m.id == 'flow';
    final status = m.status == 'downloading'
        ? m.detail
        : off
        ? 'Coming soon'
        : m.status == 'error'
        ? 'Offline'
        : null;
    const ring = Color(0xFFA855F7);
    return Opacity(
      opacity: off ? 0.55 : 1,
      child: GestureDetector(
        onTap: off
            ? null
            : () {
                HapticFeedback.selectionClick();
                app.selectModel(m.id);
              },
        child: Stack(
          clipBehavior: Clip.none,
          alignment: Alignment.topCenter,
          children: [
            AnimatedContainer(
              duration: const Duration(milliseconds: 200),
              padding: const EdgeInsets.fromLTRB(10, 14, 8, 12),
              decoration: BoxDecoration(
                color: selected
                    ? ring.withAlpha(c.isLight ? 22 : 34)
                    : c.panel2,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(
                  color: selected ? ring : c.border,
                  width: selected ? 1.6 : 1,
                ),
                boxShadow: selected
                    ? [
                        BoxShadow(
                          color: ring.withAlpha(110),
                          blurRadius: 18,
                          spreadRadius: -6,
                        ),
                      ]
                    : null,
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      GlossyIcon(
                        info?.icon ?? Icons.auto_awesome,
                        from: info?.g1 ?? Colors.white,
                        to: info?.g2 ?? c.accent,
                        size: 26,
                      ),
                      const SizedBox(width: 4),
                      Flexible(
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          alignment: Alignment.centerLeft,
                          child: Text(
                            m.shortName,
                            style: TextStyle(
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                              color: c.text,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    status ?? info?.title ?? '',
                    maxLines: 2,
                    style: TextStyle(
                      fontSize: 11.5,
                      height: 1.3,
                      color: status != null && !off ? CzColors.warn : c.muted,
                    ),
                  ),
                ],
              ),
            ),
            if (recommended)
              Positioned(
                top: -11,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    gradient: const LinearGradient(
                      colors: [Color(0xFF8B5CF6), Color(0xFFA855F7)],
                    ),
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: const Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.star_rounded, size: 11, color: Colors.white),
                      SizedBox(width: 3),
                      Text(
                        'Recommended',
                        style: TextStyle(
                          fontSize: 9.5,
                          fontWeight: FontWeight.w700,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class _Activity extends StatelessWidget {
  const _Activity({required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final items = app.chats.take(3).toList();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            const SizedBox(width: 4),
            Icon(Icons.schedule_rounded, color: c.muted, size: 24),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                'Recent Activity',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 17,
                  fontWeight: FontWeight.w700,
                  color: c.text,
                ),
              ),
            ),
            TextButton(
              onPressed: () => app.goTo(AppTab.history),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    'See All',
                    style: TextStyle(
                      color: c.isLight ? c.accentText : const Color(0xFFC084FC),
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(width: 4),
                  Icon(
                    Icons.arrow_forward_rounded,
                    size: 18,
                    color: c.isLight ? c.accentText : const Color(0xFFC084FC),
                  ),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 6),
        if (items.isEmpty)
          CzCard(
            child: Row(
              children: [
                const GlossyIcon(
                  Icons.folder_rounded,
                  from: Color(0xFFF0ABFC),
                  to: Color(0xFFA855F7),
                  size: 40,
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Text(
                    'Nothing here yet. Ask a question or start your first project.',
                    style: TextStyle(color: c.muted),
                  ),
                ),
              ],
            ),
          )
        else
          for (final chat in items) ...[
            ActivityCard(app: app, chat: chat),
            const SizedBox(height: 10),
          ],
      ],
    );
  }
}

/// একটা চ্যাট বা প্রজেক্টের সারি (Home আর History-তে)
class ActivityCard extends StatelessWidget {
  const ActivityCard({
    super.key,
    required this.app,
    required this.chat,
    this.onDelete,
  });

  final AppState app;
  final Chat chat;
  final VoidCallback? onDelete;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final isCode = chat.mode == 'code';
    final built = isCode && app.hasFiles(chat);
    final (IconData icon, Color g1, Color g2) = built
        ? (
            Icons.folder_rounded,
            const Color(0xFFF0ABFC),
            const Color(0xFFA855F7),
          )
        : isCode
        ? (Icons.code_rounded, const Color(0xFF67E8F9), const Color(0xFF3B82F6))
        : (
            Icons.chat_bubble_rounded,
            const Color(0xFFC084FC),
            const Color(0xFF7C3AED),
          );
    return CzCard(
      radius: 20,
      padding: const EdgeInsets.fromLTRB(14, 12, 8, 12),
      onTap: () => app.openChat(chat.mode, chat.id),
      child: Row(
        children: [
          GlossyIcon(icon, from: g1, to: g2, size: 40),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  chat.title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 15.5,
                    fontWeight: FontWeight.w600,
                    color: c.text,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  '${built ? 'Edited' : 'Active'} ${timeAgo(chat.updatedAt)} • ${isCode ? 'Ilma Code' : 'Ilma Chat'}',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 12.5, color: c.muted),
                ),
              ],
            ),
          ),
          if (onDelete != null)
            IconButton(
              tooltip: 'Delete',
              icon: Icon(
                Icons.delete_outline_rounded,
                color: c.faint,
                size: 20,
              ),
              onPressed: onDelete,
            )
          else
            Icon(Icons.chevron_right_rounded, color: c.muted),
        ],
      ),
    );
  }
}
