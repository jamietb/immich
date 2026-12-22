/// Answers of a newer Immich server that this app's API client cannot read as they are.
///
/// The client is generated from the API of the baseline server
/// (`skylab/upstream/baseline.env`). A newer server may leave out a field that client still
/// requires, and the generated code then fails on the whole answer ("Null check operator used
/// on a null value"). What a newer server leaves out is put back here, with the value the
/// baseline server sent, before the client reads the answer.
///
/// Only fields whose old value carried no information belong here. A field the app acts on
/// needs real support for the newer server instead.
library;

/// Immich v4.0.0 removed three fields from the answers of `POST /search/metadata` and
/// `POST /search/smart` (upstream pull request 33936):
///
///  * `albums`: v3.4.2 always sent it empty (`{total: 0, count: 0, items: [], facets: []}`);
///  * `assets.facets`: v3.4.2 always sent `[]`;
///  * `assets.total`: v3.4.2 sent the number of assets in the page, the same as `count`.
///
/// Without them every search the server answers fails in a client generated from v3.4.2.
/// Called by upstream's `upgradeDto` for every answer; [value] is changed in place.
void skylabUpgradeDto(Map<dynamic, dynamic> value, String targetType) {
  switch (targetType) {
    case 'SearchResponseDto':
      value['albums'] ??= <String, dynamic>{'total': 0, 'count': 0, 'items': <dynamic>[], 'facets': <dynamic>[]};
    case 'SearchAssetResponseDto':
      value['facets'] ??= <dynamic>[];
      value['total'] ??= value['count'] ?? (value['items'] as List?)?.length ?? 0;
  }
}
