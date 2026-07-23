from core.alerting.errors import NotificationError, PRCommentError


def test_notification_error_is_an_exception():
    assert issubclass(NotificationError, Exception)
    err = NotificationError("boom")
    assert str(err) == "boom"


def test_pr_comment_error_is_an_exception():
    assert issubclass(PRCommentError, Exception)
    err = PRCommentError("boom")
    assert str(err) == "boom"
