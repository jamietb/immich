// SL-005 – the sheet of actions on a selection is tall enough for the names of its actions.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/search/widgets/selection_sheet_fit.dart';

void main() {
  test('a list that is most of the screen gets what upstream gives the sheet, or a little more', () {
    // 0.20 of 774 is 155; the actions and what the device keeps free need 164.
    expect(SelectionSheetFit.shareOf(774, bottomInset: 34), closeTo(164 / 774, 1e-9));
    expect(SelectionSheetFit.shareOf(1000), SelectionSheetFit.usualShare);
    expect(SelectionSheetFit.shareOf(900, bottomInset: 34), SelectionSheetFit.usualShare);
  });

  test('a short list gives the sheet the height of its actions, above what the device keeps free', () {
    // The search screen of release 4.0.1-003 on a 6.3-inch iPhone: 453 points of list under the header.
    final share = SelectionSheetFit.shareOf(453, bottomInset: 34);
    expect(share * 453, closeTo(SelectionSheetFit.actionsHeight + 34, 1e-9));
    expect(share, greaterThan(0.3));
    expect(SelectionSheetFit.shareOf(453), closeTo(130 / 453, 1e-9));
  });

  test('a list with hardly any height: the sheet does not start over all of it', () {
    expect(SelectionSheetFit.shareOf(120, bottomInset: 34), SelectionSheetFit.mostShare);
  });

  test('no height to go by: what upstream gives it', () {
    expect(SelectionSheetFit.shareOf(double.infinity), SelectionSheetFit.usualShare);
    expect(SelectionSheetFit.shareOf(0), SelectionSheetFit.usualShare);
  });

  testWidgets('the sheet is built for the height of the list it lies over', (tester) async {
    final shares = <double>[];
    Widget app(double height) => MediaQuery(
      data: const MediaQueryData(viewPadding: EdgeInsets.only(bottom: 34)),
      child: Directionality(
        textDirection: TextDirection.ltr,
        child: Align(
          alignment: Alignment.topCenter,
          child: SizedBox(
            height: height,
            child: Stack(
              children: [
                SelectionSheetFit(
                  builder: (share) {
                    shares.add(share);
                    return const SizedBox.expand();
                  },
                ),
              ],
            ),
          ),
        ),
      ),
    );

    await tester.pumpWidget(app(453));
    expect(shares.last, closeTo(164 / 453, 1e-9));

    // The header above the list grew: the same sheet takes a larger share of what is left.
    await tester.pumpWidget(app(380));
    expect(shares.last, closeTo(164 / 380, 1e-9));
  });
}
