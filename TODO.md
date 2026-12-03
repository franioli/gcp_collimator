# TODO

- **fix**: finish and test the log panel.
- **bug**: when a user run the matching of a point on the series and rejects the matches, then it is not possible anymore to re-run the matching of that point on the series (matching seems to run from the log, but nothign changes in the GUI, i get no more points matched or to review)
- **improvement**: reorganize the left panel of the gui and create a section project where you have the button open project, set project mode, project coordinate system (only for georeferenced), then import and export
- **improvement**: when reviewing the matched points, when user accept a match, automatically switch the image panel to the next image in the list, so that user can quickly review all the images. Also add keyboard shortcuts to accept/reject matches and move to the next image.
- **feature**: Possiblity to delete images from a project.
- **fix**: **Ctrl+A in the Images table**: today it only selects all points in the
  Points table (`selectAllShown`). It should select all the images shown by the
  list (respecting the "only images that may see the point" filter) and open
  them in the windows, like Ctrl+click does, so the Images table behaves like the Points table.